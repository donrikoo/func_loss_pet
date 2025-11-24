import numpy as np
# РЕГРЕССИЯ

def mse_loss(y_true, y_pred):
    return np.mean((np.array(y_true) - np.array(y_pred)) ** 2)

def mae_loss(y_true, y_pred):
    return np.mean(np.abs(np.array(y_true) - np.array(y_pred)))

def huber_loss(y_true, y_pred, delta=1.0):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    error = np.abs(y_true - y_pred)
    
    quadratic = np.minimum(error, delta)
    linear = error - quadratic
    return np.mean(0.5 * quadratic ** 2 + delta * linear)

def log_cosh_loss(y_true, y_pred):
    error = np.array(y_true) - np.array(y_pred)
    return np.mean(np.log(np.cosh(error)))

# КЛАССИФИКАЦИЯ

def binary_cross_entropy(y_true, y_pred, epsilon=1e-12):
    y_pred = np.clip(np.array(y_pred), epsilon, 1. - epsilon)
    return -np.mean(np.array(y_true) * np.log(y_pred) + (1 - np.array(y_true)) * np.log(1 - y_pred))

def categorical_cross_entropy(y_true, y_pred, epsilon=1e-12):
    y_pred = np.clip(np.array(y_pred), epsilon, 1. - epsilon)
    
    if len(np.array(y_true).shape) == 1:
        y_true_one_hot = np.zeros_like(y_pred)
        y_true_one_hot[np.arange(len(y_true)), y_true] = 1
    else:
        y_true_one_hot = np.array(y_true)
    
    return -np.mean(np.sum(y_true_one_hot * np.log(y_pred), axis=1))

def focal_loss(y_true, y_pred, gamma=2, epsilon=1e-12):
    y_true = np.array(y_true)
    y_pred = np.clip(np.array(y_pred), epsilon, 1. - epsilon)
    
    pt = y_true * y_pred + (1 - y_true) * (1 - y_pred)
    focal_weight = (1 - pt) ** gamma
    
    bce = - (y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    return np.mean(focal_weight * bce)

def hinge_loss(y_true, y_pred):
    y_true_transformed = np.where(np.array(y_true) == 1, 1, -1)
    return np.mean(np.maximum(0, 1 - y_true_transformed * np.array(y_pred)))

# СПЕЦИАЛИЗИРОВАННЫЕ ФУНКЦИИ

def dice_loss(y_true, y_pred, epsilon=1e-12):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred)
    
    dice_coeff = (2. * intersection + epsilon) / (union + epsilon)
    return 1 - dice_coeff

def triplet_loss(anchor, positive, negative, margin=0.5):
    anchor = np.array(anchor)
    positive = np.array(positive)
    negative = np.array(negative)
    
    pos_distance = np.sum((anchor - positive) ** 2)
    neg_distance = np.sum((anchor - negative) ** 2)
    
    return np.maximum(0, pos_distance - neg_distance + margin)

def contrastive_loss(x1, x2, y, margin=1.0):
    x1 = np.array(x1)
    x2 = np.array(x2)
    y = np.array(y)
    
    distance_squared = np.sum((x1 - x2) ** 2)
    distance = np.sqrt(distance_squared)
    
    similar_loss = distance_squared
    dissimilar_loss = np.maximum(0, margin - distance) ** 2
    
    return y * similar_loss + (1 - y) * dissimilar_loss

def label_smoothing(y_true, num_classes, alpha=0.1):
    y_true = np.array(y_true)
    y_smooth = np.full((len(y_true), num_classes), alpha / (num_classes - 1), dtype=float)
    y_smooth[np.arange(len(y_true)), y_true] = 1 - alpha
    return y_smooth

# ДАННЫЕ

# Регрессия
y_true_reg = [1.5, 2.0, 3.2, 4.1]
y_pred_reg = [1.2, 2.5, 2.9, 3.9]

# Бинарная классификация
y_true_bin = [0, 1, 1, 0]
y_pred_bin = [0.2, 0.8, 0.6, 0.1]

# Многоклассовая классификация
y_true_cat = [0, 2, 1]
y_pred_cat = [[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.2, 0.5, 0.3]]

# Специализированные примеры
anchor = [1.0, 0.5]
positive = [1.1, 0.4]
negative = [0.3, 0.1]

x1 = [0.1, 0.2]
x2_similar = [0.12, 0.18]
x2_dissimilar = [0.9, 0.8]

# ВЫЧИСЛЕНИЕ ПОТЕРЬ

print("РЕГРЕССИЯ")
print(f"MSE: {mse_loss(y_true_reg, y_pred_reg):.4f}")
print(f"MAE: {mae_loss(y_true_reg, y_pred_reg):.4f}")
print(f"Huber Loss: {huber_loss(y_true_reg, y_pred_reg):.4f}")
print(f"Log-Cosh Loss: {log_cosh_loss(y_true_reg, y_pred_reg):.4f}")

print("\nКЛАССИФИКАЦИЯ")
print(f"Binary Cross-Entropy: {binary_cross_entropy(y_true_bin, y_pred_bin):.4f}")
print(f"Categorical Cross-Entropy: {categorical_cross_entropy(y_true_cat, y_pred_cat):.4f}")
print(f"Focal Loss (gamma=2): {focal_loss(y_true_bin, y_pred_bin, gamma=2):.4f}")
print(f"Hinge Loss: {hinge_loss(y_true_bin, y_pred_bin):.4f}")

print("\nСПЕЦИАЛИЗИРОВАННЫЕ ФУНКЦИИ")
print(f"Dice Loss: {dice_loss(y_true_bin, y_pred_bin):.4f}")
print(f"Triplet Loss: {triplet_loss(anchor, positive, negative):.4f}")
print(f"Contrastive Loss (похожие): {contrastive_loss(x1, x2_similar, y=1):.4f}")
print(f"Contrastive Loss (непохожие): {contrastive_loss(x1, x2_dissimilar, y=0):.4f}")

print("\nLABEL SMOOTHING")
print(f"Исходные метки: {y_true_cat}")
y_true_smooth = label_smoothing(y_true_cat, num_classes=3, alpha=0.1)
print(f"Сглаженные метки:\n{y_true_smooth}")
print(f"Categorical CE без сглаживания: {categorical_cross_entropy(y_true_cat, y_pred_cat):.4f}")
print(f"Categorical CE со сглаживанием: {categorical_cross_entropy(y_true_smooth, y_pred_cat):.4f}")