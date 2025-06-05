# -*- coding: utf-8 -*-
"""convert yolo dataset to rampp finetune dataset(without annotation)
"""
from dataclasses import dataclass
import os
import json
from tqdm import tqdm
from tqdm.contrib.concurrent import thread_map


@dataclass
class Item:
    image_path: str
    union_label_id: list
    parse_label_id: list
    caption: str = ''


def get_all_images(f):
    image_paths = []
    for root, dirs, files in os.walk(f):
        for file in files:
            if file.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff', '.webp', '.jfif')):
                image_paths.append(os.path.join(root, file))
    return image_paths


def _read_ann_txt(txt_dir):
    anns = []
    if not os.path.exists(txt_dir): return anns
    with open(txt_dir, 'r') as f:
        data = f.readlines()
        for line in data:
            line = line.split(' ')
            line = [float(item) for item in line]
            line[0] = int(line[0])
            anns.append(line)
    return anns


def get_yolo_item(args):
    yolo_image_root, yolo_txt_root, img_item = args
    sub_f = os.path.relpath(img_item, yolo_image_root)
    txt = os.path.join(yolo_txt_root, os.path.splitext(sub_f)[0] + '.txt')
    anns = _read_ann_txt(txt)
    labels = [ann[0] for ann in anns]
    return (img_item, labels)


def yolo2ramppdataset(yolo_image_root, yolo_txt_root, save_json):
    img_list = get_all_images(yolo_image_root)
    args = [(yolo_image_root, yolo_txt_root, img_item) for img_item in img_list]
    results = thread_map(get_yolo_item, args)
    ret = []
    for item in tqdm(results):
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

    fire.Fire(yolo2ramppdataset)
