# BuzzSet detection checkpoints

| File | Model | Seed | sha256 |
| - | - | - | - |
| rfdetr_large_640_seed0.pth  | RF-DETR Large | 0  | 91774ffc4a2289b4a6d14472f5f360fbe55b05e877aa6ac4787b33cb62ca4799 |
| rfdetr_large_640_seed42.pth | RF-DETR Large | 42 | ba24bd78ee1ef8653f6dd06bec92e63182ed524811343faedc51de56acdc5f93 |
| rfdetr_large_640_seed66.pth | RF-DETR Large | 66 | a85c647a3392c146aed96593b8b6dc348f25fb645ab098e78627069eef0d7134 |
| yolo26x_640_seed0.pt        | YOLO26x       | 0  | 2abebc7248e9496f9353cc2dd2b716e7d2ec322a52dd2642c37310f569a95edd |
| yolo26x_640_seed42.pt       | YOLO26x       | 42 | 120acd5e407fc122ac78c5c11a8264872b41ac7a65c770770f1f6bb365270b46 |
| yolo26x_640_seed66.pt       | YOLO26x       | 66 | 8936b358fa3787d61ffb4e7b1c7af1ca4ac09f31e146f7b505ed2125c8902ecf |

## Training
Fine-tuned from the COCO checkpoints on 640 px tiles of the BuzzSet train split (DDP, batch 24 per GPU, lr 1e-5).
Evaluated with SAHI (640 px slices, 20 % overlap) on full keyframes. Exact configs: `configs/training/` in the repository.
RF-DETR checkpoints need `rfdetr>=1.6.5,<1.7`; YOLO checkpoints need `ultralytics>=8.4.70,<8.5`.

## Usage

    buzzset-predict --data /path/to/BuzzSet --config configs/eval/rfdetr_large.yaml --splits test

The kit downloads and verifies these files automatically on first use.

## License
- RF-DETR checkpoints: Apache-2.0 (as RF-DETR).
- YOLO26x checkpoints: AGPL-3.0 (derived from Ultralytics YOLO26).
