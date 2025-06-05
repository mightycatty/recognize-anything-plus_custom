# -*- coding: utf-8 -*-
"""read result from python main.py and analysis the metrics
"""
import json

import numpy as np
from torchmetrics.classification import MultilabelPrecision, MultilabelRecall, MultilabelAveragePrecision
import torch


def parse_result(result_json):
    """
    result format, each line:json.dumps({'image': image_path, 'tag_output': tag_output}, ensure_ascii=False) + '\n'
    """
    results = {}
    with open(result_json, 'r') as f:
        data = f.readlines()
        for item in data:
            item = json.loads(item.strip())
            image_path = item['image']
            tag_output = item['tag_output']
            results[image_path] = tag_output
    return results


def main():
    with open('/mnt/juicefs/cv_tikv/heshuai/datasets/projects/ad_data/advertisement_0901_redownload/classes.txt',
              'r') as f:
        classes = f.readlines()
        classes = [item.strip() for item in classes]
    preds = parse_result('./result.json')
    for key, value in preds.items():
        labels = [0] * len(classes)
        for label_name, score in value.items():
            label_id = classes.index(label_name)
            labels[label_id] = score
        preds[key] = labels
    gts = {}
    with open(r'/mnt/juicefs/cv_tikv/heshuai/datasets/projects/ad_data/advertisement_0901_redownload/dataset.txt',
              'r') as f:
        data = f.readlines()
        data = [item.strip() for item in data]
        for item in data:
            img_name, label = item.split(' ')
            label = [int(i) for i in label.split(',')]
            # convert to one hot
            label = [1 if i in label else 0 for i in range(len(classes))]
            gts[img_name] = label
    gts_m = [gts[key] for key in gts.keys()]
    gts_m = np.stack(gts_m, axis=0)

    preds_m = [preds[key] for key in preds.keys()]
    preds_m = np.stack(preds_m, axis=0)
    print(MultilabelAveragePrecision(num_labels=len(classes), average=None)(torch.tensor(preds_m), torch.tensor(gts_m)))
    print(MultilabelAveragePrecision(num_labels=len(classes), average='macro')(torch.tensor(preds_m),
                                                                               torch.tensor(gts_m)))


if __name__ == '__main__':
    main()
