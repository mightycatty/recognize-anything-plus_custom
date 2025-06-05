'''
 * The Recognize Anything Plus Model (RAM++)
 * Written by Xinyu Huang
'''
import json
import warnings

import numpy as np
import torch
from torch import nn

import torch.nn.functional as F
from ram.models.bert import BertConfig, BertLMHeadModel, BertModel
from ram.models.swin_transformer import SwinTransformer
from ram.models.utils import *

warnings.filterwarnings("ignore")


def create_tagging_criterion(type, **kwargs):
    if type == 'asl':
        tagging_loss_function = AsymmetricLoss(gamma_neg=7,
                                               gamma_pos=0,
                                               clip=0.05)
    elif type == 'bce':
        tagging_loss_function = torch.nn.BCEWithLogitsLoss()
    else:
        raise NotImplementedError
    return tagging_loss_function


class CustomRAMPlus(nn.Module):
    def __init__(self,
                 med_config=f'{CONFIG_PATH}/configs/med_config.json',
                 image_size=384,
                 text_encoder_type='bert-base-uncased',
                 vit='base',
                 vit_grad_ckpt=False,
                 vit_ckpt_layer=0,
                 threshold=0.5,
                 descript_num=51,
                 delete_tag_index=[],
                 label_embed=None,
                 tag_list=f'{CONFIG_PATH}/data/ram_tag_list.txt',
                 freeze_vision_encoder=False,
                 enable_clip_distill_loss=True,
                 enable_alignment_loss=True,
                 loss='asl',
                 stage='eval', *args, **kwargs):
        r""" The Recognize Anything Plus Model (RAM++) inference module.
        RAM++ is a strong image tagging model, which can recognize any category with high accuracy using tag categories.
        Described in the paper "Open-Set Image Tagging with Multi-Grained Text Supervision" https://arxiv.org/abs/2310.15200

        Args:
            med_config (str): path for the mixture of encoder-decoder model's configuration file
            image_size (int): input image size
            vit (str): model size of vision transformer
            threshold (int): tagging threshold
            delete_tag_index (list): delete some tags that may disturb captioning
        """
        super().__init__()
        self.loss = loss
        self.enable_clip_distill_loss = enable_clip_distill_loss
        self.enable_alignment_loss = enable_alignment_loss
        self.freeze_vision_encoder = freeze_vision_encoder
        self.descript_num = descript_num

        # create image encoder
        if vit == 'swin_b':
            if image_size == 224:
                vision_config_path = f'{CONFIG_PATH}/configs/swin/config_swinB_224.json'
            elif image_size == 384:
                vision_config_path = f'{CONFIG_PATH}/configs/swin/config_swinB_384.json'
            vision_config = read_json(vision_config_path)
            assert image_size == vision_config['image_res']
            # assert config['patch_size'] == 32
            vision_width = vision_config['vision_width']

            self.visual_encoder = SwinTransformer(
                img_size=vision_config['image_res'],
                patch_size=4,
                in_chans=3,
                embed_dim=vision_config['embed_dim'],
                depths=vision_config['depths'],
                num_heads=vision_config['num_heads'],
                window_size=vision_config['window_size'],
                mlp_ratio=4.,
                qkv_bias=True,
                drop_rate=0.0,
                drop_path_rate=0.1,
                ape=False,
                patch_norm=True,
                use_checkpoint=False)

            if stage == 'train_from_scratch':
                # download from https://github.com/microsoft/Swin-Transformer
                state_dict = torch.load(vision_config['ckpt'], map_location="cpu")['model']

                for k in list(state_dict.keys()):
                    if 'relative_position_bias_table' in k:
                        dst_num_pos = (2 * vision_config['window_size'] - 1) ** 2
                        state_dict[k] = interpolate_relative_pos_embed(state_dict[k], dst_num_pos, param_name=k)
                    elif ('relative_position_index' in k) or ('attn_mask' in k):
                        del state_dict[k]

                print("### Load Vision Backbone", vit)
                msg = self.visual_encoder.load_state_dict(state_dict, strict=False)
                print("missing_keys: ", msg.missing_keys)
                print("unexpected_keys: ", msg.unexpected_keys)

        elif vit == 'swin_l':
            if image_size == 224:
                vision_config_path = f'{CONFIG_PATH}/configs/swin/config_swinL_224.json'
            elif image_size == 384:
                vision_config_path = f'{CONFIG_PATH}/configs/swin/config_swinL_384.json'
            vision_config = read_json(vision_config_path)
            assert image_size == vision_config['image_res']
            # assert config['patch_size'] == 32
            vision_width = vision_config['vision_width']

            self.visual_encoder = SwinTransformer(
                img_size=vision_config['image_res'],
                patch_size=4,
                in_chans=3,
                embed_dim=vision_config['embed_dim'],
                depths=vision_config['depths'],
                num_heads=vision_config['num_heads'],
                window_size=vision_config['window_size'],
                mlp_ratio=4.,
                qkv_bias=True,
                drop_rate=0.0,
                drop_path_rate=0.1,
                ape=False,
                patch_norm=True,
                use_checkpoint=False,

            )

            if stage == 'train_from_scratch':
                # download from https://github.com/microsoft/Swin-Transformer
                state_dict = torch.load(vision_config['ckpt'], map_location="cpu")['model']

                for k in list(state_dict.keys()):
                    if 'relative_position_bias_table' in k:
                        dst_num_pos = (2 * vision_config['window_size'] - 1) ** 2
                        state_dict[k] = interpolate_relative_pos_embed(state_dict[k], dst_num_pos, param_name=k)
                    elif ('relative_position_index' in k) or ('attn_mask' in k):
                        del state_dict[k]

                print("### Load Vision Backbone", vit)
                msg = self.visual_encoder.load_state_dict(state_dict, strict=False)
                print("missing_keys: ", msg.missing_keys)
                print("unexpected_keys: ", msg.unexpected_keys)

        else:
            self.visual_encoder, vision_width = create_vit(
                vit, image_size, vit_grad_ckpt, vit_ckpt_layer)

        if self.freeze_vision_encoder:
            print('Freeze vision encoder')
            self.visual_encoder.eval()
            for param in self.visual_encoder.parameters():
                param.requires_grad = False

        # create tokenzier
        self.tokenizer = init_tokenizer(text_encoder_type)

        self.delete_tag_index = delete_tag_index

        # load tag list
        self.tag_list = self.load_tag_list(tag_list)

        # create image-tag recognition decoder
        self.threshold = threshold
        self.num_class = len(self.tag_list)
        q2l_config = BertConfig.from_json_file(f'{CONFIG_PATH}/configs/q2l_config.json')
        q2l_config.encoder_width = 512
        self.tagging_head = BertModel(config=q2l_config,
                                      add_pooling_layer=False)
        self.tagging_head.resize_token_embeddings(len(self.tokenizer))

        if q2l_config.hidden_size != 512:
            self.wordvec_proj = nn.Linear(512, q2l_config.hidden_size)
        else:
            self.wordvec_proj = nn.Identity()

        self.fc = nn.Linear(q2l_config.hidden_size, 1)

        self.del_selfattention()

        self.image_proj = nn.Linear(vision_width, 512)

        self.tagging_loss_function = create_tagging_criterion(loss)

        self.text_alignment_loss_function = AsymmetricLoss(gamma_neg=4,
                                                           gamma_pos=0,
                                                           clip=0.05)
        if self.descript_num == 1:
            print('description_num is 1, reweight mechanism will be disabled')
        else:
            self.reweight_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        if label_embed is not None:
            label_embed_np = np.load(label_embed).astype(np.float32)
            self.label_embed = nn.Parameter(torch.from_numpy(label_embed_np))
            print('Load label embedding from', label_embed)
        else:
            print('description embedding is not provided, randomly initialize')
            self.label_embed = nn.Parameter(torch.rand(self.num_class * self.descript_num, q2l_config.encoder_width))

    def load_tag_list(self, tag_list_file):
        with open(tag_list_file, 'r', encoding="utf-8") as f:
            tag_list = f.read().splitlines()
        tag_list = np.array(tag_list)
        return tag_list

    # delete self-attention layer of image-tag recognition decoder to reduce computation, follower Query2Label
    def del_selfattention(self):
        del self.tagging_head.embeddings
        for layer in self.tagging_head.encoder.layer:
            del layer.attention

    def _visual_forward(self, image):
        if self.freeze_vision_encoder:
            self.visual_encoder.eval()
            with torch.no_grad():
                image_embeds = self.visual_encoder(image)
        else:
            image_embeds = self.visual_encoder(image)
        return image_embeds

    def _get_label_embed(self, image_embeds):
        if self.descript_num > 1:
            image_cls_embeds = image_embeds[:, 0, :]
            ###===========multi tag des reweight==============###
            bs = image_embeds.shape[0]
            des_per_class = int(self.label_embed.shape[0] / self.num_class)
            image_cls_embeds = image_cls_embeds / image_cls_embeds.norm(dim=-1, keepdim=True)
            reweight_scale = self.reweight_scale.exp()
            logits_per_image = (reweight_scale * image_cls_embeds @ self.label_embed.t())
            logits_per_image = logits_per_image.view(bs, -1, des_per_class)

            weight_normalized = F.softmax(logits_per_image, dim=2)
            label_embed_reweight = torch.empty(bs, self.num_class, 512).to(image_cls_embeds.device).to(
                image_cls_embeds.dtype)

            for i in range(bs):
                reshaped_value = self.label_embed.view(-1, des_per_class, 512)
                product = weight_normalized[i].unsqueeze(-1) * reshaped_value
                label_embed_reweight[i] = product.sum(dim=1)
        else:
            label_embed_reweight = self.label_embed.unsqueeze(0).repeat(image_embeds.shape[0], 1, 1)
        label_embed = torch.nn.functional.relu(self.wordvec_proj(label_embed_reweight))
        return label_embed

    def _get_logits(self, text_embeds, image_embeds, image_atts):
        tagging_embed = self.tagging_head(
            encoder_embeds=text_embeds,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=False,
            mode='tagging',
        )
        logits = self.fc(tagging_embed[0]).squeeze(-1)
        return logits

    def forward(self, image, caption, image_tag, clip_feature, batch_text_embed):
        """
        call function as forward

        Args:
            image: type: torch.Tensor  shape: batch_size * 3 * 384 * 384
            caption: type: list[string]  len: batch_size
            tag: type: torch.Tensor   shape: batch * class_num (e.g. 3429)   value: positive sample is 1.0, negative sample is 0.0

        Returns:
            loss: type: torch.Tensor
        """
        image_embeds = self._visual_forward(image)
        image_embeds = self.image_proj(image_embeds)

        image_atts = torch.ones(image_embeds.size()[:-1],
                                dtype=torch.long).to(image.device)
        ##================= Distillation from CLIP ================##
        if self.enable_clip_distill_loss:
            image_cls_embeds = image_embeds[:, 0, :]
            loss_dis = F.l1_loss(image_cls_embeds, clip_feature)
        else:
            loss_dis = torch.tensor(0.0).to(image.device)
        ##================= Image Tagging ================##
        label_embed = self._get_label_embed(image_embeds)
        logits = self._get_logits(label_embed, image_embeds, image_atts)

        loss_tag = self.tagging_loss_function(logits, image_tag.float())
        if self.loss == 'asl':
            loss_tag = loss_tag / image_tag.shape[0]

        ##================= Image-text Alignment ================##
        if self.enable_alignment_loss:
            batch_text_embed = torch.nn.functional.relu(self.wordvec_proj(batch_text_embed.to(self.label_embed.dtype)))
            batch_text_embed = batch_text_embed.unsqueeze(0).repeat(image_embeds.shape[0], 1, 1)
            alignment_logits = self._get_logits(batch_text_embed, image_embeds, image_atts)

            with torch.no_grad():
                alignment_targets = torch.zeros(alignment_logits.size()).to(image.device)
                alignment_targets.fill_diagonal_(1)

            loss_alignment = self.text_alignment_loss_function(alignment_logits, alignment_targets) / \
                             alignment_targets.shape[0]
        else:
            loss_alignment = torch.tensor(0.0).to(image.device)

        return loss_tag, loss_dis, loss_alignment

    def generate_tag(self,
                     image,
                     ):
        image_embeds = self._visual_forward(image)
        image_embeds = self.image_proj(image_embeds)

        image_atts = torch.ones(image_embeds.size()[:-1],
                                dtype=torch.long).to(image.device)

        label_embed = self._get_label_embed(image_embeds)
        logits = self._get_logits(label_embed, image_embeds, image_atts)
        scores = torch.sigmoid(logits).cpu().numpy()

        # tag_output = {}
        # tag_output_chinese = {}
        # for i in range(scores.shape[0]):
        #     for label_idx, score in enumerate(scores[i]):
        #         if score > threshold:
        #             tag_output[self.tag_list[label_idx]] = float(score)
        return scores

    # TODO: not working atm
    def generate_tag_openset(self,
                             image,
                             threshold=0.68,
                             tag_input=None,
                             ):

        image_embeds = self._visual_forward(image)

        image_atts = torch.ones(image_embeds.size()[:-1],
                                dtype=torch.long).to(image.device)

        image_cls_embeds = image_embeds[:, 0, :]
        image_spatial_embeds = image_embeds[:, 1:, :]

        bs = image_spatial_embeds.shape[0]

        des_per_class = int(self.label_embed.shape[0] / self.num_class)

        image_cls_embeds = image_cls_embeds / image_cls_embeds.norm(dim=-1, keepdim=True)
        reweight_scale = self.reweight_scale.exp()
        logits_per_image = (reweight_scale * image_cls_embeds @ self.label_embed.t())
        logits_per_image = logits_per_image.view(bs, -1, des_per_class)

        weight_normalized = F.softmax(logits_per_image, dim=2)
        label_embed_reweight = torch.empty(bs, self.num_class, 512).to(image.device).to(image.dtype)

        for i in range(bs):
            # 这里对 value_ori 进行 reshape，然后使用 broadcasting
            reshaped_value = self.label_embed.view(-1, des_per_class, 512)
            product = weight_normalized[i].unsqueeze(-1) * reshaped_value
            label_embed_reweight[i] = product.sum(dim=1)

        label_embed = torch.nn.functional.relu(self.wordvec_proj(label_embed_reweight))

        # recognized image tags using alignment decoder
        tagging_embed = self.tagging_head(
            encoder_embeds=label_embed,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=False,
            mode='tagging',
        )

        logits = self.fc(tagging_embed[0]).squeeze(-1)

        targets = torch.where(
            torch.sigmoid(logits) > self.class_threshold.to(image.device),
            torch.tensor(1.0).to(image.device),
            torch.zeros(self.num_class).to(image.device))

        tag = targets.cpu().numpy()
        tag[:, self.delete_tag_index] = 0
        tag_output = []
        for b in range(bs):
            index = np.argwhere(tag[b] == 1)
            token = self.tag_list[index].squeeze(axis=1)
            tag_output.append(' | '.join(token))

        return tag_output


def load_checkpoint(model, url_or_filename):
    if is_url(url_or_filename):
        cached_file = download_cached_file(url_or_filename,
                                           check_hash=False,
                                           progress=True)
        checkpoint = torch.load(cached_file, map_location='cpu')
    elif os.path.isfile(url_or_filename):
        checkpoint = torch.load(url_or_filename, map_location='cpu')
    else:
        raise RuntimeError('checkpoint url or path is invalid')

    state_dict = checkpoint['model']

    state_dict['visual_encoder.pos_embed'] = interpolate_pos_embed(
        state_dict['visual_encoder.pos_embed'], model.visual_encoder)
    if 'visual_encoder_m.pos_embed' in model.state_dict().keys():
        state_dict['visual_encoder_m.pos_embed'] = interpolate_pos_embed(
            state_dict['visual_encoder_m.pos_embed'], model.visual_encoder_m)
    for key in model.state_dict().keys():
        if key in state_dict.keys():
            if state_dict[key].shape != model.state_dict()[key].shape:
                del state_dict[key]

    msg = model.load_state_dict(state_dict, strict=False)
    print('load checkpoint from %s' % url_or_filename)
    return model, msg


def load_checkpoint_swinbase(model, url_or_filename, kwargs):
    if kwargs['image_size'] == 224:
        vision_config_path = f'{CONFIG_PATH}/configs/swin/config_swinB_224.json'
    elif kwargs['image_size'] == 384:
        vision_config_path = f'{CONFIG_PATH}/configs/swin/config_swinB_384.json'
    window_size = read_json(vision_config_path)['window_size']
    print('--------------')
    print(url_or_filename)
    print('--------------')
    load_label_embed = kwargs.get('load_label_embed', True)

    if is_url(url_or_filename):
        cached_file = download_cached_file(url_or_filename,
                                           check_hash=False,
                                           progress=True)
        checkpoint = torch.load(cached_file, map_location='cpu')
    elif os.path.isfile(url_or_filename):
        checkpoint = torch.load(url_or_filename, map_location='cpu')
    else:
        raise RuntimeError('checkpoint url or path is invalid')

    state_dict = checkpoint['model']

    for k in list(state_dict.keys()):
        if 'relative_position_bias_table' in k:
            dst_num_pos = (2 * window_size - 1) ** 2
            state_dict[k] = interpolate_relative_pos_embed(state_dict[k],
                                                           dst_num_pos,
                                                           param_name=k)
        elif ('relative_position_index' in k) or ('attn_mask' in k):
            del state_dict[k]
        elif "vision_multi" in k:
            state_dict[k.replace("vision_multi",
                                 "tagging_head")] = state_dict.pop(k)
        elif k == 'label_embed':
            if not load_label_embed:
                print('warning, remove label embed for finetune, please set to true when doing inference')
                state_dict.pop(k)

    msg = model.load_state_dict(state_dict, strict=False)
    print('load checkpoint from %s' % url_or_filename)
    return model, msg


def load_checkpoint_swinlarge(model, url_or_filename, kwargs):
    if kwargs['image_size'] == 224:
        vision_config_path = f'{CONFIG_PATH}/configs/swin/config_swinL_224.json'
    elif kwargs['image_size'] == 384:
        vision_config_path = f'{CONFIG_PATH}/configs/swin/config_swinL_384.json'
    load_label_embed = kwargs.get('load_label_embed', True)
    window_size = read_json(vision_config_path)['window_size']
    print('--------------')
    if is_url(url_or_filename):
        cached_file = download_cached_file(url_or_filename,
                                           check_hash=False,
                                           progress=True)
        checkpoint = torch.load(cached_file, map_location='cpu')
    elif os.path.isfile(url_or_filename):
        checkpoint = torch.load(url_or_filename, map_location='cpu')
    else:
        raise RuntimeError('checkpoint url or path is invalid')

    state_dict = checkpoint['model']

    for k in list(state_dict.keys()):
        if 'relative_position_bias_table' in k:
            dst_num_pos = (2 * window_size - 1) ** 2
            state_dict[k] = interpolate_relative_pos_embed(state_dict[k],
                                                           dst_num_pos,
                                                           param_name=k)
        elif ('relative_position_index' in k) or ('attn_mask' in k):
            del state_dict[k]
        elif "vision_multi" in k:
            state_dict[k.replace("vision_multi",
                                 "tagging_head")] = state_dict.pop(k)
        elif k == 'label_embed':
            if not load_label_embed:
                print('warning, remove label embed for finetune, please set to true when doing inference')
                state_dict.pop(k)
            else:
                print('loading label embed from checkpoint, this will overwrite label description embedding')

    msg = model.load_state_dict(state_dict, strict=False)
    print('load checkpoint from %s' % url_or_filename)
    return model, msg


def load_checkpoint_wrapper(model, pretrained, kwargs):
    if pretrained:
        if kwargs['vit'] == 'swin_b':
            model, msg = load_checkpoint_swinbase(model, pretrained, kwargs)
        elif kwargs['vit'] == 'swin_l':
            model, msg = load_checkpoint_swinlarge(model, pretrained, kwargs)
        else:
            model, msg = load_checkpoint(model, pretrained)
        print('vit:', kwargs['vit'])
    #         print('msg', msg)
    freeze_visual_encoder = kwargs.get('freeze_visual_encoder', False)
    if freeze_visual_encoder:
        print('freezing visual encoder')
        model.visual_encoder.eval()
        model.visual_encoder.requires_grad_(False)
    freeze_label_embed = kwargs.get('freeze_label_embed', True)  # set to true for openset abbility
    if freeze_label_embed:
        print('freezing label embed')
        model.label_embed.requires_grad = False
    freeze_tagging_head = kwargs.get('freeze_tagging_head', False)
    if freeze_tagging_head:
        print('freezing tagging head')
        model.tagging_head.eval()
        model.tagging_head.requires_grad_(False)
        model.fc.eval()
        model.image_proj.eval()
        model.image_proj.requires_grad_(False)
        model.wordvec_proj.eval()
        model.wordvec_proj.requires_grad_(False)
        model.fc.requires_grad_(False)
    # print all trainable parameters
    print('all trainable parameters:')
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(name + '\n')
    return model


# load RAM++ pretrained model parameters
def ram_plus(pretrained='', **kwargs):
    model = CustomRAMPlus(**kwargs)
    model = load_checkpoint_wrapper(model, pretrained, kwargs)
    return model
