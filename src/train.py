import datetime
import json
import os
import random
import time
from pathlib import Path
import clip
import numpy as np
import ruamel.yaml as yaml
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist
from ram.data import create_sampler, create_loader

from rampp_custom import utils
from rampp_custom.dataset import create_dataset
from rampp_custom.ram_plus import ram_plus
from rampp_custom.utils import cosine_lr_schedule
from src.utils import build_text_embed
from src.model import get_metrics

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
