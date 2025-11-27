import torchmetrics

def get_metrics(num_classes):
    metrics = {
        'ap': torchmetrics.AveragePrecision(task='multilabel', num_classes=num_classes, num_labels=num_classes),
        'acc': torchmetrics.Accuracy(task='multilabel', num_classes=num_classes, num_labels=num_classes),
    }
    return metrics
