import torch

def _prepare_batch(batch, device, batch_fn):
    """
    将批次张量移到指定设备，组装模型输入和监督目标。
    输入：含 obs 和 action 的批次字典、设备 device 和可选处理函数 batch_fn。
    输出：
        默认返回 ((obs,), actions)。提供 batch_fn 时返回 batch_fn(obs, actions) 的结果。
        第一项是供 model(*model_inputs) 解包的输入元组，第二项是目标张量。
    """
    obs = batch["obs"].to(device)
    actions = batch["action"].to(device)
    if batch_fn is None:
        return (obs,), actions
    return batch_fn(obs, actions)

def train_one_epoch(
    model,
    batches,
    optimizer,
    loss_function,
    device,
    batch_fn=None,
    ema_model=None,
):
    """
    遍历一轮训练批次，用优化器更新模型参数。

    输入：模型、批次迭代器、优化器、损失函数、设备和可选批次处理函数 batch_fn。
    传入 ema_model 时，每次更新模型后同步更新一份平滑权重。
    输出：按样本数加权的平均训练损失，类型为 float。
    """
    model.train()
    total_loss = 0.0
    # total_samples 用于记录训练集中样本的总数量，以便在计算平均损失时使用。
    total_samples = 0

    for batch in batches:
        # targets 是监督目标
        model_inputs, targets = _prepare_batch(
            batch, device, batch_fn
        )
        # 优化器的梯度清零，避免梯度累积
        optimizer.zero_grad()
        predictions = model(*model_inputs)
        loss = loss_function(predictions, targets)
        loss.backward()
        # 更新模型参数
        optimizer.step()
        # 只跟踪更新后的参数，EMA 副本不参与反向传播。
        if ema_model is not None:
            ema_model.update_parameters(model)
        # 计算当前批次的样本数量
        current_batch_size = targets.shape[0]
        # loss.item() 取出标量损失（脱离计算图），乘以批大小再累加
        total_loss += loss.item() * current_batch_size
        total_samples += current_batch_size

    if total_samples == 0:
        raise ValueError("没有可用于训练的样本")
    # 这样最后一个批次不满时也不会让平均值失真。比 total_loss += loss.item() 再除以批次数更准确
    return total_loss / total_samples

"""
为什么优化器从外面传进来，而不是在这个函数内部创建？
因为这个函数每个 epoch 都会被调用。
Adam 优化器会维护过去梯度的相关统计量。我们希望这些信息在不同 epoch 之间持续保留，
所以在完整训练开始时创建一次，之后反复使用同一个优化器。
同理，也不能每轮重新创建一个模型，否则学到的参数就会被重新初始化。
"""

def evaluate(
    model,
    batches,
    loss_function,
    device,
    batch_fn=None,
):
    """
    关闭梯度计算，评估模型在给定数据集上的表现。
    """
    # 设置模型为评估模式
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for batch in batches:
            model_inputs, targets = _prepare_batch(
                batch, device, batch_fn
            )
            # 使用模型预测动作
            predictions = model(*model_inputs)
            loss = loss_function(
                predictions,
                targets,
            )
            current_batch_size = targets.shape[0]
            # 累加当前批次的损失和样本数量，用于计算平均损失
            total_loss += loss.item() * current_batch_size
            total_samples += current_batch_size

    if total_samples == 0:
        raise ValueError("没有可用于评估的样本")

    return total_loss / total_samples
