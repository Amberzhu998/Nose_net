# dataset settings
dataset_type = 'VOCDataset'
data_root = ''
img_norm_cfg = dict(mean=[111.89, 111.89, 111.89],
                    std=[27.62, 27.62, 27.62],
                    to_rgb=True)


train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', img_scale=(512, 512), keep_ratio=True),
    dict(type='RandomFlip', flip_ratio=0.5),
    dict(type='Normalize', **img_norm_cfg),

    dict(type='Pad', size_divisor=32),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels']),
]
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='MultiScaleFlipAug',
         img_scale=(512, 512),
         flip=False,
         transforms=[
             dict(type='Resize', keep_ratio=True),
             dict(type='RandomFlip'),
             dict(type='Normalize', **img_norm_cfg),
             dict(type='Pad', size_divisor=32),
             dict(type='ImageToTensor', keys=['img']),
             dict(type='Collect', keys=['img']),
         ])
]

data = dict(
    samples_per_gpu=2,
    workers_per_gpu=2,
    persistent_workers=True,
    train=dict(type='RepeatDataset',
               times=3,
               sampler=dict(type='DefaultSampler', shuffle=True),
               batch_sampler=dict(type='AspectRatioBatchSampler'),
               dataset=dict(
                   type=dataset_type,
                   ann_file=[
                       data_root + '',

                   ],
                   img_prefix=[data_root + ''],
                   pipeline=train_pipeline)),
    val=dict(type=dataset_type,
             ann_file=data_root + '',
             img_prefix=data_root + '',
             pipeline=test_pipeline),
    test=dict(type=dataset_type,
              ann_file=data_root + '',
              img_prefix=data_root + '',
              pipeline=test_pipeline)
)


val_evaluator = dict(type='VOCMetric', metric='mAP', eval_mode='11points')
test_evaluator = val_evaluator


