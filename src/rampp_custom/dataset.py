import json

from PIL import Image
from PIL import ImageFile
from ram.data.dataset import pretrain_dataset
from ram.data.randaugment import RandomAugment
from ram.data.utils import pre_caption
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms.functional import InterpolationMode
from torchvision.transforms import Normalize, Compose, Resize, ToTensor

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None

import os

import torch
import numpy as np


def convert_to_rgb(image):
    return image.convert("RGB")


def create_transforms(config):
    normalize = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    min_scale = config.get('min_scale', 0.5)
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(config['image_size'], scale=(min_scale, 1.0),
                                     interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        RandomAugment(2, 5, isPIL=True, augs=['Identity', 'AutoContrast', 'Brightness', 'Sharpness', 'Equalize',
                                              'ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate']),
        transforms.ToTensor(),
        normalize,
    ])

    transform_val = transforms.Compose([
        convert_to_rgb,
        Resize((config['image_size'], config['image_size'])),
        ToTensor(),
        normalize,
    ])

    transform_inputsize_224 = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(min_scale, 1.0), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        RandomAugment(2, 5, isPIL=True, augs=['Identity', 'AutoContrast', 'Brightness', 'Sharpness', 'Equalize',
                                              'ShearX', 'ShearY', 'TranslateX', 'TranslateY', 'Rotate']),
        transforms.ToTensor(),
        normalize,
    ])
    return transform_train, transform_val, transform_inputsize_224


class CustomFinetuneDataset(Dataset):
    def __init__(self, ann_file, transform, transform_224, class_num=4585, root=''):
        self.ann = []
        for f in ann_file:
            print('loading ' + f)
            ann = json.load(open(f, 'r'))
            self.ann += ann

        self.transform = transform
        self.transform_224 = transform_224
        self.class_num = class_num
        self.root = root

    def is_caption_available(self):
        index = np.random.randint(0, len(self.ann))
        ann = self.ann[index]
        caption = ann.get('caption', None)
        if caption is None or len(caption) == 0:
            return False
        else:
            return True

    def __len__(self):
        return len(self.ann)

    def __getitem__(self, index):

        ann = self.ann[index]

        image_path_use = os.path.join(self.root, ann['image_path'])
        image = Image.open(image_path_use).convert('RGB')
        image = self.transform(image)

        image_224 = Image.open(image_path_use).convert('RGB')
        image_224 = self.transform_224(image_224)

        # required for tag2text support
        if ann.get('union_label_id') is not None:
            num = ann['union_label_id']
            image_tag = np.zeros([self.class_num])
            image_tag[num] = 1
            image_tag = torch.tensor(image_tag, dtype=torch.long)
        else:
            image_tag = None

        caption = ann.get('caption', None)
        if caption is not None and len(caption) > 0:
            caption_index = np.random.randint(0, len(ann['caption']))
            caption = ann['caption'][caption_index]
        else:
            caption = ''  # caption placeholder
        caption = pre_caption(caption, 30)

        # ignore parse_tag in json file
        # num = ann['parse_label_id'][caption_index]
        # parse_tag = np.zeros([self.class_num])
        # parse_tag[num] = 1
        # parse_tag = torch.tensor(parse_tag, dtype=torch.long)
        # else:
        #     TODO: print('WARNING: modified due to list index out of range')
        parse_tag = image_tag

        return image, image_224, caption, image_tag, parse_tag


def create_dataset(dataset, config):
    transform_train, transform_val, transform_inputsize_224 = create_transforms(config)
    val_dataset = None
    if dataset == 'pretrain':
        train_dataset = pretrain_dataset(config['train_file'], transform_train, class_num=config['class_num'],
                                         root=config['image_path_root'])

    elif dataset == 'finetune':
        train_dataset = CustomFinetuneDataset(config['train_file'], transform_train, transform_inputsize_224,
                                              class_num=config['class_num'], root=config['image_path_root'])
        if config.get('val_file', None) is not None and len(config['val_file']) > 0:
            val_dataset = CustomFinetuneDataset(config['val_file'], transform_train, transform_inputsize_224,
                                                class_num=config['class_num'], root=config['image_path_root_val'])
        else:
            print('val file is not provided, there will be no validation dataset')
    else:
        raise NotImplementedError('valid dataset:pretrain, finetune')

    return train_dataset, val_dataset
