import os
import torch
from ram.transform import get_transform
from rampp_custom.dataset import create_transforms
from PIL import Image
from tqdm import tqdm
import json
from rampp_custom.ram_plus import ram_plus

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
