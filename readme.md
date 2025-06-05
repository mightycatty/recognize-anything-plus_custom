## Fintune RAM++ on your own Dataset

Repo for finetuning RAM++ on custom dataset.

### Training

#### Prepare data

- train_file

> json file, which contains a list of dicts, each dict contains `image_path`, `caption`, `union_label_id` (
> parse_label_id is ignored).
>
> e.g. `[{"image_path": "xxx.jpg", "caption": ["xxx"], "union_label_id": [1, 2, 3, ...]}, ...]`

- tag_list

> txt file, one label per line

- label_embed(Optinial)

> label description embeddings, should be size of (description_num*num_tags/class, embedding_dim)
>
> checkout official ram repo for how to generate label description embeddings


PS:

- For captioning

1. If caption is not provided or enable_alignment_loss is set to False, it will be a simple multi label classification
   task.
2. You can generate your own caption with any captioning model or MLLM.(I use qwenvl2 and internvl to generate captions)
3. caption should be a list, which contains one or multiple caption per image. Random one will be used at training
   phase.

- For description embedding

#### Start training

- Prepare config file

```bash
cp ./configs/default.yaml my_config.ymal # make necessary modifications
```

or put into opt in args, e.g.: --opt enable_alignment_loss=False --opt alignment_loss_weight=True. Will overwrite config
in *.yaml

- Start training

```bash
torchrun --nproc_per_node=8 ./src/main.py train \
  --model-type ram_plus \
  --config ./configs/default.yaml  \
  --checkpoint /where_you_put_the_pretrained_checkpoint/ram_plus_swin_large_14m.pth \
  --output-dir outputs/exp_test 
```

Config Examples:

1. Multi-label Classification Task

Freeze all layers of RAM++ and train only description embedding (similar to linear-probe or prompt-tuning).

```bash
torchrun --nproc_per_node=8 ./src/main.py train \
  --model-type ram_plus \
  --config ./configs/default.yaml  \
  --checkpoint /where_you_put_the_pretrained_checkpoint/ram_plus_swin_large_14m.pth \
  --output-dir outputs/exp_test \
  --opt enable_alignment_loss=False \
  --opt freeze_visual_encoder=True \
  --opt freeze_tagging_head=True \
  --opt freeze_label_embed=False \
  --opt loss=bce
```

2. Multi task training(classification and alignment loss)

Unfreeze tagging head and freeze description embedding(
for openset tagging capability).

```bash
torchrun --nproc_per_node=8 ./src/main.py train \
  --model-type ram_plus \
  --config ./configs/default.yaml  \
  --checkpoint /where_you_put_the_pretrained_checkpoint/ram_plus_swin_large_14m.pth \
  --output-dir outputs/exp_test \
  --opt enable_alignment_loss=True \
  --opt freeze_visual_encoder=True \
  --opt freeze_tagging_head=False \
  --opt freeze_label_embed=True \
  --opt loss=bce
```

#### Testing

```bash
python ./src/main.py predict \
  --config ./configs/default.yaml  \
  --checkpoint your_finetuned_checkpoint.pth \
  --output-dir outputs/exp_test \
  --predict \
  --image to_test_image_or_folder \
  --save_json result.json
```

### Helpful script
```bash
# script for converting yolo dataset to ram++ training dataset
python tools/convert_yolo_dataset.py
```

### Acknowledgements

This work is based on excellent work
from [xinyu1205/recognize-anything](https://github.com/xinyu1205/recognize-anything)