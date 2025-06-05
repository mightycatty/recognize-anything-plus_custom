'''
 * RAM++ & RAM & Tag2Text finetune
 * Written by Xinyu Huang
'''
import argparse
import datetime
import json
import os
import random
import time
from pathlib import Path
import torchmetrics
import clip
import numpy as np
import ruamel.yaml as yaml
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from ram.data import create_sampler, create_loader
from easydict import EasyDict

from rampp_custom import utils
from rampp_custom.dataset import create_dataset
from rampp_custom.ram_plus import ram_plus
from rampp_custom.utils import cosine_lr_schedule


def build_text_embed(model_clip, caption):
    run_on_gpu = torch.cuda.is_available()
    with torch.no_grad():
        texts = clip.tokenize(caption, truncate=True)  # tokenize
        if run_on_gpu:
            texts = texts.cuda()
            model_clip = model_clip.cuda()
        text_embeddings = model_clip.encode_text(texts)
        text_embeddings /= text_embeddings.norm(dim=-1, keepdim=True)
    return text_embeddings


def train_ram_plus(model, data_loader, optimizer, epoch, device, config, model_clip):
    # train
    model.train()

    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=50, fmt='{value:.6f}'))
    metric_logger.add_meter('loss_tag', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    if config.enable_clip_distill_loss:
        metric_logger.add_meter('loss_dis', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))
    if config.enable_alignment_loss:
        metric_logger.add_meter('loss_alignment', utils.SmoothedValue(window_size=50, fmt='{value:.4f}'))

    header = 'Train Epoch: [{}]'.format(epoch)
    print_freq = 50

    data_loader.sampler.set_epoch(epoch)

    for i, (image, image_224, caption, image_tag, _) in enumerate(
            metric_logger.log_every(data_loader, print_freq, header)):
        optimizer.zero_grad()

        batch_text_embed = build_text_embed(model_clip, caption)

        image = image.to(device, non_blocking=True)

        if config.get('enable_clip_distill_loss', True):
            with torch.no_grad():
                image_224 = image_224.to(device, non_blocking=True)
                clip_image_feature = model_clip.encode_image(image_224)
        else:
            clip_image_feature = None

        loss_tag, loss_dis, loss_alignment = model(image, caption, image_tag, clip_image_feature, batch_text_embed)
        loss = loss_tag + loss_dis + loss_alignment

        loss.backward()
        optimizer.step()

        metric_logger.update(loss_tag=loss_tag.item())
        if config.enable_clip_distill_loss:
            metric_logger.update(loss_dis=loss_dis.item())
        if config.enable_alignment_loss:
            metric_logger.update(loss_alignment=loss_alignment.item())
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger.global_avg())
    return {k: "{:.3f}".format(meter.global_avg) for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def predict_entry(args, config):
    from ram.transform import get_transform
    from rampp_custom.dataset import create_transforms
    from PIL import Image
    from tqdm import tqdm
    import json

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    _, transform, _ = create_transforms(config)

    ####### load model
    config['load_label_embed'] = True  # load pretrain embeddings, note that this is for closed-set setting
    model = ram_plus(pretrained=args.checkpoint,
                     **config,
                     )
    model.eval()

    model = model.to(device)
    print('predicting: ', args.image)
    if os.path.isdir(args.image):
        images = [os.path.join(args.image, img) for img in os.listdir(args.image)]
    else:
        images = [args.image]
    f = open(args.save_json, 'w', encoding='utf-8') if args.save_json else None
    for image in tqdm(images):
        try:
            image_path = image
            image = transform(Image.open(image)).unsqueeze(0).to(device)
            scores = model.generate_tag(image)
            tag_output = {model.tag_list[i]: float(scores[0][i]) for i in range(scores.shape[1]) if
                          float(scores[0][i]) > args.threshold}
            # sort tags
            if len(tag_output) > 0:
                tag_output = {k: v for k, v in sorted(tag_output.items(), key=lambda item: item[1], reverse=True)}
            if args.verbose:
                print(image_path, tag_output)
            if f is not None:
                f.write(json.dumps({'image': image_path, 'tag_output': tag_output}, ensure_ascii=False) + '\n')
                f.flush()
        except Exception as e:
            print('error', e)
    if f is not None:
        f.close()


def get_metrics(num_classes):
    metrics = {
        'ap': torchmetrics.AveragePrecision(task='multilabel', num_classes=num_classes, num_labels=num_classes),
        'acc': torchmetrics.Accuracy(task='multilabel', num_classes=num_classes, num_labels=num_classes),
    }
    return metrics


def train_entry(args, config):
    utils.init_distributed_mode(args)

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = True

    #### Dataset #### 
    print("Creating dataset")
    datasets = [create_dataset('finetune', config)]
    train_datasets = [item[0] for item in datasets]
    val_datasets = [item[1] for item in datasets]

    if not train_datasets[0].is_caption_available():
        config.enable_alignment_loss = False
        print('caption is not available, disable alignment loss')
    print('number of training samples: %d' % len(train_datasets[0]))

    num_tasks = utils.get_world_size()
    global_rank = utils.get_rank()
    samplers = create_sampler(train_datasets, [True], num_tasks, global_rank)

    train_data_loader = \
        create_loader(train_datasets, samplers, batch_size=[config['batch_size']], num_workers=[4], is_trains=[True],
                      collate_fns=[None])[0]
    val_data_loader = None
    if any([True for item in val_datasets if item is not None]):
        val_samplers = create_sampler(val_datasets, [False], num_tasks, global_rank)
        val_data_loader = \
            create_loader(val_datasets, val_samplers, batch_size=[config['batch_size']], num_workers=[4],
                          is_trains=[False],
                          collate_fns=[None])[0]  # TODO: processed as normal dataset instead of list

    print("Creating model")
    if args.checkpoint:
        print("load from:", args.checkpoint)

    #### Model ####
    print("Creating pretrained CLIP model")
    model_clip, _ = clip.load("ViT-B/16", device=device)

    print("Creating RAM model")
    # load_label_embed = config.get('load_label_embed', True)
    model = ram_plus(pretrained=args.checkpoint,
                     **config,
                     )

    model = model.to(device)

    ### Frozen CLIP model ###
    model_clip = model_clip.to(device)
    for _, param in model_clip.named_parameters():
        param.requires_grad = False
    optimizer = torch.optim.AdamW(filter(lambda x: x.requires_grad, model.parameters()), lr=config['init_lr'],
                                  weight_decay=config['weight_decay'])
    start_epoch = 0
    model_without_ddp = model
    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module
    print("Start training")
    start_time = time.time()
    metrics = get_metrics(config['class_num'])
    for epoch in range(start_epoch, config['max_epoch']):

        cosine_lr_schedule(optimizer, epoch, config['max_epoch'], config['init_lr'], config['min_lr'])

        train_stats = train_ram_plus(model, train_data_loader, optimizer, epoch, device, config, model_clip)

        if utils.is_main_process():
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         'epoch': epoch,
                         }
            save_obj = {
                'model': model_without_ddp.state_dict(),
                'optimizer': optimizer.state_dict(),
                'config': config,
                'epoch': epoch,
            }
            torch.save(save_obj, os.path.join(args.output_dir, 'checkpoint_%02d.pth' % epoch))

            with open(os.path.join(args.output_dir, "log.txt"), "a") as f:
                f.write(json.dumps(log_stats) + "\n")

        dist.barrier()

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


def parse_merge_config(opt: str, config: dict):
    if opt is None: return config
    extra_config = {}
    for item in opt:
        k, v = item.split('=')
        extra_config[k] = yaml.load(v, Loader=yaml.Loader)
    config.update(extra_config)
    return config


def cli():
    import sys
    script = 'python main.py'
    mode = sys.argv[1]
    sys.argv = sys.argv[1:]
    if mode in ['-h', '--help']:
        print(f"""{script} predict -h/--help for predict mode usage\n
            {script} train -h/--help for predict mode usage\n
        """
              )
        return
    elif mode == 'train':
        parser = argparse.ArgumentParser()
        parser.add_argument('--config', default='./configs/pretrain.yaml')
        parser.add_argument('--opt', action='append', type=str, default=None,
                            help='optional config, key=value, will override configs in config file')

        parser.add_argument('--output-dir', default='output/Pretrain')
        parser.add_argument('--checkpoint', default='')
        parser.add_argument('--device', default='cuda')
        parser.add_argument('--seed', default=42, type=int)
        parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
        parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
        parser.add_argument('--distributed', default=True, type=bool)
        args = parser.parse_args()
        # print config and args
        config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
        parse_merge_config(args.opt, config)
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        yaml.dump(config, open(os.path.join(args.output_dir, 'config.yaml'), 'w'))
        config = EasyDict(config)
        train_entry(args, config)
    elif mode == 'predict':
        parser = argparse.ArgumentParser()
        # training and misc args
        parser.add_argument('--config', default='./configs/pretrain.yaml')
        parser.add_argument('--opt', action='append', type=str, default=None,
                            help='optional config, key=value, will override configs in config file')
        parser.add_argument('--checkpoint', default='')
        parser.add_argument('--verbose', action='store_true', default=False)
        parser.add_argument('--device', default='cuda')
        parser.add_argument('--image', type=str, help='image or image folder to predict')
        parser.add_argument('--save_json', type=str, default=None,
                            help='save prediction result to json file, wont save if None')
        parser.add_argument('--threshold', type=float, default=0.1, help='prediction threshold')
        args = parser.parse_args()
        config = yaml.load(open(args.config, 'r'), Loader=yaml.Loader)
        parse_merge_config(args.opt, config)
        config = EasyDict(config)
        predict_entry(args, config)
    else:
        print('undefined mode')
        exit(0)


if __name__ == '__main__':
    cli()
