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
cp ./src/conf/config.yaml my_config.yaml # make necessary modifications
```

- Start training

```bash
torchrun --nproc_per_node=8 src/main.py \
    mode=train \
    train_args.checkpoint=/where_you_put_the_pretrained_checkpoint/ram_plus_swin_large_14m.pth \
    train_args.output_dir=outputs/exp_test \
    model_config.batch_size=64
```
Note: You can override any config value from the command line using `key=value` syntax.

Config Examples:

1. Multi-label Classification Task

Freeze all layers of RAM++ and train only description embedding (similar to linear-probe or prompt-tuning).

```bash
torchrun --nproc_per_node=8 src/main.py \
    mode=train \
    train_args.checkpoint=/where_you_put_the_pretrained_checkpoint/ram_plus_swin_large_14m.pth \
    train_args.output_dir=outputs/exp_test \
    model_config.enable_alignment_loss=False \
    model_config.freeze_visual_encoder=True \
    model_config.freeze_tagging_head=True \
    model_config.freeze_label_embed=False \
    model_config.loss=bce
```

2. Multi task training(classification and alignment loss)

Unfreeze tagging head and freeze description embedding(
for openset tagging capability).

```bash
torchrun --nproc_per_node=8 src/main.py \
    mode=train \
    train_args.checkpoint=/where_you_put_the_pretrained_checkpoint/ram_plus_swin_large_14m.pth \
    train_args.output_dir=outputs/exp_test \
    model_config.enable_alignment_loss=True \
    model_config.freeze_visual_encoder=True \
    model_config.freeze_tagging_head=False \
    model_config.freeze_label_embed=True \
    model_config.loss=bce
```

#### Testing

```bash
python src/main.py \
    mode=predict \
    predict_args.checkpoint=your_finetuned_checkpoint.pth \
    predict_args.image=to_test_image_or_folder \
    predict_args.save_json=result.json
```

### Helpful script
```bash
# script for converting yolo dataset to ram++ training dataset
python src/tools/convert_yolo_dataset.py
```

### Acknowledgements

This work is based on excellent work
from [xinyu1205/recognize-anything](https://github.com/xinyu1205/recognize-anything)
