# -*- coding: utf-8 -*-
"""convert multi-label dataset to rampp dataset
"""
from dataclasses import dataclass
import os
import json
from tqdm import tqdm
from typing import Union, List


def get_all_images(f):
    image_paths = []
    for root, dirs, files in os.walk(f):
        for file in files:
            if file.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.webp', '.jfif')):
                image_paths.append(os.path.join(root, file))
    return image_paths


@dataclass
class Item:
    image_path: str
    union_label_id: list
    parse_label_id: list
    caption: str = ''


def mlramppdataset(txt_file: Union[str, List[str]], image_root: Union[str, List[str]], save_json: str):
    if not isinstance(txt_file, list): txt_file = [txt_file]
    if not isinstance(image_root, list): image_root = [image_root]
    assert len(txt_file) == len(image_root)
    data = []
    for txt_item, image_root_item in zip(txt_file, image_root):
        with open(txt_item, 'r') as f:
            lines = f.readlines()
            for item in lines:
                item = item.strip()
                img_name, label = item.split(' ')
                img_name = os.path.join(image_root_item, img_name)
                label = [int(i) for i in label.split(',')]
                data.append((img_name, label))

    ret = []
    for item in tqdm(data):
        image_path, labels = item
        item = Item(image_path=image_path, caption='', union_label_id=labels,
                    parse_label_id=labels).__dict__
        ret.append(item)
    with open(
            save_json,
            'w') as f:
        json.dump(ret, f)
    print('dataset saved to {}'.format(save_json))


if __name__ == '__main__':
    import fire

    fire.Fire(mlramppdataset)
