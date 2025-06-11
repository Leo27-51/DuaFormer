import argparse
import torch
from experiments.exp_long_term_forecasting import Exp_Long_Term_Forecast
from experiments.exp_long_term_forecasting_partial import Exp_Long_Term_Forecast_Partial
import random
import numpy as np


if __name__ == '__main__':
    # 设置随机种子
    fix_seed = 2023
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='DuaFormer')

    # basic config
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status') #1表示训练，0表示仅测试
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='DuaFormer',
                        help='model name, options: [DuaFormer]')
    parser.add_argument('--window_size', type=int, nargs='*',  default=[2,2,2], help='status')
    parser.add_argument('--inner_size', type=int,  default=3, help='status')

    # data loader数据加载
    parser.add_argument('--data', type=str, required=True, default='custom', help='dataset type') # custom为自定义数据集
    parser.add_argument('--root_path', type=str, default='./data/electricity/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='electricity.csv', help='data csv file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    # 指定特征的类型，M表示多元时间序列，S表示单变量时间序列，MS表示多元输入，单变量输出。
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task') #默认用OT代表target，要预测的值
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    # 时间序列的时间间隔，支持不同的频率（小时、分钟、秒等）
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')# 模型检查点的位置

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')# 输入序列的长度
    parser.add_argument('--label_len', type=int, default=48, help='start token length') # 标签长度 # no longer needed in inverted Transformers
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length') # 预测序列的长度，即你希望模型预测的未来时间步数

    # model define模型定义
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size') # applicable on arbitrary number of variates in inverted Transformers适用于itransformer中任意数量的变量
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model') # 模型中隐藏层的维度（即嵌入层的大小）
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads') # 多头注意力机制中的头数
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn') #前馈网络的维度
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average') # 在计算移动平均时，取连续25个时间点的数据进行平均。
    parser.add_argument('--factor', type=int, default=1, help='attn factor') #注意力因子，可以理解为对注意力权重进行调节的一个超参数，调节它可能会影响模型在捕捉时序依赖关系时的表现。
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True) # 默认状态下，模型会采用蒸馏策略。如果你想禁用这个功能，只需在命令行中加上 --distil 参数，那么程序会将 distil 置为 False，从而取消蒸馏操作。
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout') # 丢弃率默认为0.1
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    # 如何编码时间特征  timeF：基于时间特征（如时间戳、星期几等）进行编码，这是一种常见的时间特征表示方式。
    # fixed：使用固定的时间嵌入（如通过正弦和余弦函数编码的时间信息）。
    # learned：通过学习来获得时间嵌入，意味着模型会自动学习时间特征的表示方式。
    parser.add_argument('--activation', type=str, default='gelu', help='activation') # 激活函数
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder') # 决定是否输出模型在编码器阶段计算的注意力权重
    parser.add_argument('--do_predict', action='store_true', help='whether to predict unseen future data') # 用于控制是否进行未来数据的预测

    # optimization优化
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers') # 加载数据时并行的工作线程数
    parser.add_argument('--itr', type=int, default=1, help='experiments times') # 实验的运行次数
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs') # 训练的总轮数 通常增大 epoch 数量会让模型更好地拟合数据，但也需要小心过拟合
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data') # 每次训练输入数据的批量大小，即每次更新模型时使用的样本数
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience') # 早停的耐心数
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate') # 优化器的学习率，用于控制每次更新模型参数时步长的大小。较大的学习率可能导致跳过最优解，而较小的学习率可能导致训练变得非常缓慢。
    parser.add_argument('--des', type=str, default='test', help='exp description') # 实验描述
    parser.add_argument('--loss', type=str, default='MSE', help='loss function') # 损失函数
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate') # 调整学习率的方法，通常与学习率调度器结合使用。不同类型的调整方法会根据训练过程中的损失或其他指标动态调整学习率。
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False) # 控制是否启用自动混合精度（AMP）训练

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')# gpu编号，有多个GPU时
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)# 控制是否启用多 GPU 训练
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')# 用于指定多个 GPU 的设备 ID

    # iTransformer
    parser.add_argument('--exp_name', type=str, required=False, default='MTSF',
                        help='experiemnt name, options:[MTSF, partial_train]') # 指定实验的名称，帮助区分不同的实验设置 MTSF：多时间序列预测 partial_train：部分训练（适用于使用部分数据进行训练的实验）
    parser.add_argument('--channel_independence', type=bool, default=False, help='whether to use channel_independence mechanism') # 是否使用通道独立机制
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False) # 如果你在数据预处理时进行了归一化处理，并希望将预测结果转回原始数值，可以启用此选项。
    parser.add_argument('--class_strategy', type=str, default='projection', help='projection/average/cls_token')
    # 设置不同的策略，可以选择如何在输出层处理类别信息 projection：使用投影方式来生成输出结果。
    # average：对不同类别的输出结果进行平均。
    # cls_token：使用分类标记（通常用于BERT等模型）来处理类别信息
    parser.add_argument('--target_root_path', type=str, default='./data/electricity/', help='root path of the data file')
    parser.add_argument('--target_data_path', type=str, default='electricity.csv', help='data file')# 两个结合指定存储位置和文件名
    parser.add_argument('--efficient_training', type=bool, default=False, help='whether to use efficient_training (exp_name should be partial train)') # See Figure 8 of our paper for the detail
    parser.add_argument('--use_norm', type=int, default=True, help='use norm and denorm') # 是否使用归一化
    parser.add_argument('--partial_start_index', type=int, default=0, help='the start index of variates for partial training, '
                                                                           'you can select [partial_start_index, min(enc_in + partial_start_index, N)]') # 指定部分训练的起始索引



    args = parser.parse_args() # 所有的超参数都存在这里
    args.use_gpu = True if torch.cuda.is_available() and args.use_gpu else False

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print(args)

    if args.exp_name == 'partial_train': # See Figure 8 of our paper, for the detail
        Exp = Exp_Long_Term_Forecast_Partial
    else: # MTSF: multivariate time series forecasting
        Exp = Exp_Long_Term_Forecast


    if args.is_training: # 训练
        for ii in range(args.itr):
            # setting record of experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.factor,
                args.embed,
                args.distil,
                args.des,
                args.class_strategy, ii)

            exp = Exp(args)  # set experiments
            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)

            if args.do_predict:
                print('>>>>>>>predicting : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
                exp.predict(setting, True)

            torch.cuda.empty_cache()
    else: # 测试
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.factor,
            args.embed,
            args.distil,
            args.des,
            args.class_strategy, ii)

        exp = Exp(args)  # set experiments
        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        torch.cuda.empty_cache()
