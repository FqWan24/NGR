import logging
from utils import test

logger = logging.getLogger(__name__)
best_acc = 0
best_acc_val = 0
def eval_model(args, labeled_trainloader, unlabeled_dataset, test_loader, val_loader,
          ood_loaders, model, ema_model):
    if args.amp:
        from apex import amp
    global best_acc
    global best_acc_val

    model.eval()
    if args.use_ema:
        test_model = ema_model.ema
    else:
        test_model = model
    epoch = 0
    if args.local_rank in [-1, 0]:
        test_loss, test_acc_close, test_overall, \
        test_unk, test_acc_ood, roc, close_roc \
            = test(args, test_loader, test_model, args.num_classes, epoch)

        
        logger.info('test closed acc: {:.3f}'.format(test_acc_close))
        logger.info('test overall acc: {:.3f}'.format(test_overall))
        logger.info('test roc: {:.3f}'.format(roc))
    if args.local_rank in [-1, 0]:
        args.writer.close()
