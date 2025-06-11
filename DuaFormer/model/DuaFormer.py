import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
import numpy as np
from layers import PAM
from layers.PAM import PyramidalAttentionLayer


class DualBranchEmbedding(nn.Module):
    """
    双分支特征增强嵌入层，替代DataEmbedding_inverted
    通过线性层同时提取水平与垂直维度上的特征，并融合两者

    参数:
        seq_len: 输入序列长度
        num_vars: 变量数量
        d_model: 模型隐藏维度
        embed_type: 嵌入类型
        freq: 时间频率
        dropout: dropout比率
    """

    def __init__(self, seq_len, d_model, embed_type='fixed', freq='h', dropout=0.1):
        super(DualBranchEmbedding, self).__init__()

        # 序列长度和模型维度
        self.seq_len = seq_len
        self.d_model = d_model

        # 水平维度特征提取（时间维度）- 对每个时间步的特征进行处理
        self.horizontal_branch = nn.Sequential(
            nn.Linear(seq_len, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 垂直维度特征提取（特征维度）- 对每个特征在整个时间序列上进行处理
        self.vertical_branch = nn.Sequential(
            nn.Linear(seq_len, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 特征融合层
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        # 时间特征嵌入处理（可选）
        self.handle_covariates = nn.Linear(d_model, d_model) if embed_type != 'timeF' else None

    def forward(self, x, x_mark):
        """
        前向传播

        参数:
            x: 输入数据，形状为 [batch_size, seq_len, num_vars]
            x_mark: 时间特征标记，形状为 [batch_size, seq_len, num_mark_dims]

        返回:
            输出特征，形状为 [batch_size, num_vars, d_model]
        """
        batch_size, seq_len, num_vars = x.shape

        # 调整维度，准备水平特征提取
        # [batch_size, seq_len, num_vars] -> [batch_size, num_vars, seq_len]
        x_h = x.transpose(1, 2)

        # 水平维度特征提取 (处理每个变量在时间维度上的特征)
        # [batch_size, num_vars, seq_len] -> [batch_size, num_vars, d_model]
        h_features = self.horizontal_branch(x_h)

        # 垂直维度特征提取 (处理每个时间步在变量维度上的特征)
        # [batch_size, seq_len, num_vars] -> [batch_size, num_vars, seq_len]
        x_v = x.permute(0, 2, 1)
        # [batch_size, num_vars, seq_len] -> [batch_size, num_vars, d_model]
        v_features = self.vertical_branch(x_v)

        # 特征融合
        # [batch_size, num_vars, d_model*2]
        combined_features = torch.cat([h_features, v_features], dim=2)
        # [batch_size, num_vars, d_model]
        fused_features = self.fusion(combined_features)

        # 处理协变量 (如时间戳)
        if x_mark is not None and self.handle_covariates is not None:
            # 将时间标记转换为相同格式并整合
            # [batch_size, seq_len, mark_dims] -> [batch_size, mark_dims, seq_len]
            x_mark_t = x_mark.transpose(1, 2)
            # [batch_size, mark_dims, seq_len] -> [batch_size, mark_dims, d_model]
            mark_features = self.handle_covariates(x_mark_t)
            # 将特征和标记融合，这里可以采用多种策略
            # 简单示例：将特征与第一个标记融合
            if mark_features.size(1) > 0:
                # 使用第一个时间标记特征增强所有变量特征
                mark_feature = mark_features[:, 0, :].unsqueeze(1)
                fused_features = fused_features + mark_feature

        return fused_features  # [batch_size, num_vars, d_model]


class Model(nn.Module):
    """
    基于双分支特征增强的iTransformer模型
    直接使用双分支结构替代原有的inverted embedding
    """

    def __init__(self, configs):
        super(Model, self).__init__()
        # 基本初始化
        self.seq_len = configs.seq_len  # 输入序列长度
        self.pred_len = configs.pred_len  # 输出序列长度
        self.output_attention = configs.output_attention  # 决定是否输出注意力权重
        self.use_norm = configs.use_norm  # 决定是否在模型中使用归一化层

        # 双分支特征嵌入层 - 替代原有的DataEmbedding_inverted
        self.embedding = DualBranchEmbedding(
            seq_len=configs.seq_len,
            d_model=configs.d_model,
            embed_type=configs.embed,
            freq=configs.freq,
            dropout=configs.dropout
        )

        # 分类策略
        self.class_strategy = configs.class_strategy

        # 编码器结构
        self.encoder = Encoder(
            [
                PyramidalAttentionLayer(
                    d_model=configs.d_model,
                    n_heads=configs.n_heads,
                    d_ff=configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                    window_size=configs.window_size if hasattr(configs, 'window_size') else [2, 2, 2],
                    inner_size=configs.inner_size if hasattr(configs, 'inner_size') else 3
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # 预测投影层
        self.projector = nn.Linear(configs.d_model, configs.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """
        预测函数

        参数:
            x_enc: 输入序列, [batch_size, seq_len, num_vars]
            x_mark_enc: 输入序列的标记
            x_dec: 解码输入序列 (在纯编码器架构中不使用)
            x_mark_dec: 解码输入序列的标记 (在纯编码器架构中不使用)

        返回:
            dec_out: 预测结果, [batch_size, pred_len, num_vars]
        """
        # 数据标准化
        if self.use_norm:
            # Normalization from Non-stationary Transformer
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev

        # 获取变量数量
        batch_size, seq_len, num_vars = x_enc.shape

        # 使用双分支特征嵌入 - 直接变换为 [batch_size, num_vars, d_model]
        enc_out = self.embedding(x_enc, x_mark_enc)

        # 通过编码器 - 维度保持 [batch_size, num_vars, d_model]
        enc_out, attns = self.encoder(enc_out, attn_mask=None)

        # 预测 - [batch_size, num_vars, d_model] -> [batch_size, num_vars, pred_len]
        dec_out = self.projector(enc_out)

        # 调整维度顺序 - [batch_size, num_vars, pred_len] -> [batch_size, pred_len, num_vars]
        dec_out = dec_out.permute(0, 2, 1)

        # 反归一化
        if self.use_norm:
            # De-Normalization from Non-stationary Transformer
            dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
            dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out  # [batch_size, pred_len, num_vars]

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        """
        模型前向传播

        参数与forecast函数相同

        返回:
            dec_out: 预测结果，形状为 [batch_size, pred_len, num_vars]
        """
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [batch_size, pred_len, num_vars]