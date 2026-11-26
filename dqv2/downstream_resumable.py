"""Recover within a training epoch using the frozen downstream model and SGD recipe."""
import argparse
import math
import time

import numpy as np
import torch
from torchvision.models import resnet18

import downstream as frozen


def _latest_checkpoint(epoch_file, batch_file, device, experiment):
    latest = None
    from_batch = False
    for path in (epoch_file, batch_file):
        if not path.is_file():
            continue
        record = torch.load(path, weights_only=False, map_location=device, mmap=True)
        if experiment is not None and record.get('experiment') != experiment.checkpoint_spec:
            raise ValueError(f'Checkpoint supervision mismatch: {path}')
        # An epoch may have been committed before its last batch snapshot was removed.
        if latest is None or len(record['loss']) >= len(latest['loss']):
            latest, from_batch = record, path == batch_file
    return latest, from_batch


def _fit_epochs(classes, arm, audit, seed, device, threads, save_every, on_save, *, experiment=None):
    tag = f'{classes}_{arm}_{audit}_{seed}'
    marker = frozen.OUT/(tag+'.json') if experiment is None else experiment.marker
    if marker.exists():
        return
    raw, cache = frozen.V1, frozen.CACHE
    epoch_file = cache/'checkpoints'/(tag+'.pt') if experiment is None else experiment.epoch_file
    batch_file = cache/'batch_checkpoints'/(tag+'.pt') if experiment is None else experiment.batch_file
    stamp = {} if experiment is None else {'experiment': experiment.checkpoint_spec}
    epoch_file.parent.mkdir(exist_ok=True)
    batch_file.parent.mkdir(exist_ok=True)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if experiment is None:
        target = frozen.training_labels(classes, arm, audit, device)
    groups = np.load(raw/f'groups{classes}.npy', mmap_mode='r')
    train_ids = np.sort(np.unique(groups[:50000], return_index=True)[1])
    if experiment is not None:
        np.testing.assert_array_equal(train_ids, experiment.ids)
    images = torch.from_numpy(np.load(raw/f'images{classes}.npy', mmap_mode='c')).to(device)
    mean = torch.tensor([.485,.456,.406], device=device).view(1,3,1,1)
    std = torch.tensor([.229,.224,.225], device=device).view(1,3,1,1)
    checkpoint, from_batch = _latest_checkpoint(epoch_file, batch_file, device, experiment)
    model = resnet18()
    if checkpoint is None:
        model.load_state_dict(torch.load(raw/'weights/resnet18-f37072fd.pth', weights_only=True))
    model.fc = torch.nn.Linear(model.fc.in_features, classes)
    model = model.to(device=device, memory_format=torch.channels_last)
    opt = torch.optim.SGD([
        {'params':[p for name,p in model.named_parameters() if not name.startswith('fc.')], 'lr':.006},
        {'params':model.fc.parameters(), 'lr':.04},
    ], momentum=.9, weight_decay=.0002)
    losses, elapsed = [], 0.
    partial = None
    if checkpoint is not None:
        model.load_state_dict(checkpoint['state'])
        opt.load_state_dict(checkpoint['opt'])
        rng.bit_generator.state = checkpoint['rng']
        losses, elapsed = checkpoint['loss'], checkpoint['elapsed']
        if from_batch:
            partial = checkpoint['progress']
        del checkpoint
    for ep in range(len(losses), 30):
        model.train()
        for group, lr in zip(opt.param_groups, (.006,.04)):
            group['lr'] = lr*(1+math.cos(math.pi*ep/29))/2
        if partial is None:
            order, next_batch, epoch_seconds = rng.permutation(len(train_ids)), 0, 0.
            summed = torch.zeros((), device=device)
        else:
            order, next_batch = np.asarray(partial['order']), partial['next_batch']
            epoch_seconds, summed = partial['seconds'], partial['summed'].to(device)
            partial = None
        batches = np.array_split(order, math.ceil(len(train_ids)/128))
        started = time.monotonic()
        for batch_index in range(next_batch, len(batches)):
            batch = batches[batch_index]
            pack = images[train_ids[batch]]
            flips = rng.random(len(batch)) < .5
            pack[flips] = pack[flips].flip((-1,))
            x = frozen.normalize_batch(pack, mean, std)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = (torch.nn.functional.cross_entropy(logits, target[batch]) if experiment is None
                    else experiment.loss(logits, batch))
            loss.backward()
            opt.step()
            summed += loss.detach()*len(batch)
            completed = batch_index+1
            if (completed == 8 or completed % save_every == 0) and completed < len(batches):
                epoch_seconds += time.monotonic()-started
                progress = dict(next_batch=completed, total_batches=len(batches), order=torch.from_numpy(order),
                                seconds=epoch_seconds, summed=summed)
                frozen.atomic_save(dict(state=model.state_dict(), opt=opt.state_dict(),
                    rng=rng.bit_generator.state, loss=losses, elapsed=elapsed, progress=progress, **stamp), batch_file)
                if on_save is not None:
                    on_save('batch', completed)
                started = time.monotonic()
        elapsed += epoch_seconds + time.monotonic()-started
        losses.append(float(summed)/len(train_ids))
        frozen.atomic_save(dict(state=model.state_dict(),opt=opt.state_dict(),rng=rng.bit_generator.state,
                                loss=losses,elapsed=elapsed, **stamp), epoch_file)
        batch_file.unlink(missing_ok=True)
        print(tag, ep+1, round(losses[-1],4), round(elapsed,1), flush=True)
        if on_save is not None:
            on_save('epoch', ep+1)
    opt.zero_grad(set_to_none=True)
    del opt
    if experiment is not None:
        return model, losses, elapsed
    frozen.finish_training(model, images, mean, std, classes, arm, audit, seed, device, losses, elapsed)


def train(classes, arm, audit, seed, device, threads, *, save_every=32, on_save=None):
    _fit_epochs(classes, arm, audit, seed, device, threads, save_every, on_save)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--classes', type=int, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--audit', type=int, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--device', choices=['cpu'], default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    train(args.classes, args.arm, args.audit, args.seed, args.device, args.threads)
