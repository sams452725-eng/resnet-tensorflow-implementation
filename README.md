# ResNet: Deep Residual Learning 논문 구현 (TensorFlow/Keras)

> He et al., *"Deep Residual Learning for Image Recognition"*, CVPR 2016
> Residual Block을 `keras.layers.Layer` 서브클래싱으로 직접 구현하고, 논문의 핵심 실험인 **Plain Net vs ResNet degradation 비교(Fig. 6)** 를 CIFAR-10에서 재현할 수 있게 만든 레포지토리입니다. 학습된 모델을 **SavedModel / TFLite(FP16, INT8 양자화)** 로 내보내는 경량화 단계까지 포함합니다.

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-FF6F00?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?logo=keras&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)

---

## 1. 논문 요약

| 항목 | 내용 |
|---|---|
| 문제 | 네트워크를 깊게 쌓으면 오히려 **train error까지 증가**하는 degradation 문제 (과적합이 아님) |
| 아이디어 | 레이어가 H(x)를 직접 학습하는 대신 **잔차 F(x) = H(x) − x** 를 학습하도록 shortcut(identity) 연결 추가 |
| 효과 | 추가 파라미터 없이(identity shortcut) 최적화가 쉬워져 152층까지 학습 가능, ILSVRC 2015 1위 |
| 구조 | BasicBlock(3x3-3x3, ResNet-18/34), Bottleneck(1x1-3x3-1x1, ResNet-50+), CIFAR용 6n+2 구조 |

## 2. 아키텍처

```mermaid
flowchart TB
    subgraph Basic[BasicBlock]
      x1[x] --> c1[Conv3x3-BN-ReLU] --> c2[Conv3x3-BN] --> add1((+)) --> r1[ReLU]
      x1 -- identity / 1x1 projection / zero-pad --> add1
    end
    subgraph Bottle[Bottleneck]
      x2[x] --> b1[Conv1x1-BN-ReLU] --> b2[Conv3x3-BN-ReLU] --> b3[Conv1x1 x4-BN] --> add2((+)) --> r2[ReLU]
      x2 -- projection --> add2
    end
    subgraph Plain[PlainBlock - 비교군]
      x3[x] --> p1[Conv3x3-BN-ReLU] --> p2[Conv3x3-BN-ReLU]
    end
```

```mermaid
flowchart LR
    I[32x32x3] --> S[Conv3x3 16 + BN + ReLU]
    S --> S1[Stage1: n x Block 16ch]
    S1 --> S2[Stage2: n x Block 32ch, stride 2]
    S2 --> S3[Stage3: n x Block 64ch, stride 2]
    S3 --> G[GlobalAveragePooling] --> D[Dense → logits]
```

## 3. 구현 포인트

| 논문 | 코드 | 설명 |
|---|---|---|
| Residual Learning (Eq.1) | `resnet/blocks.py::BasicBlock` | `relu(F(x) + shortcut(x))`, `get_config` 구현으로 `.keras` 직렬화 지원 |
| Shortcut Option A | `BasicBlock(shortcut="A")` | CIFAR 모델용 파라미터 없는 zero-padding shortcut (stride 2 subsampling + 채널 padding) |
| Shortcut Option B | `BasicBlock(shortcut="B")` | 차원이 바뀔 때만 1x1 projection conv |
| Bottleneck (Fig.5) | `Bottleneck` | expansion=4, ResNet-50 구성 |
| Plain 비교군 | `PlainBlock`, `plain20/56` | shortcut만 제거한 동일 구조 → degradation 재현 |
| CIFAR 6n+2 (Sec 4.2) | `resnet/models.py::_cifar_net` | ResNet-20(n=3), ResNet-56(n=9) |
| 학습 설정 | `train.py` | SGD(momentum 0.9, nesterov), L2 1e-4, He 초기화, 4px pad + random crop + flip |

**엔지니어링**
- `tf.data` 파이프라인: `map(num_parallel_calls=AUTOTUNE)` → `batch` → `prefetch`로 GPU 유휴 시간 최소화
- **Mixed Precision(`mixed_float16`)**, 마지막 Dense는 float32로 유지해 수치 안정성 확보
- Keras Callbacks: `ReduceLROnPlateau`, `EarlyStopping(restore_best_weights)`, `ModelCheckpoint`, `TensorBoard(histogram)`, `CSVLogger`
- `resnet/export.py`: SavedModel + **TFLite FP32/FP16/INT8(full integer, representative dataset)** 변환 및 TFLite 정확도 검증
- pytest로 블록별 출력 shape, ResNet-20의 블록 수(=9) 검증 + GitHub Actions CI(ruff, pytest)

## 4. 프로젝트 구조

```
resnet-tensorflow-implementation/
├── resnet/
│   ├── blocks.py        # BasicBlock / Bottleneck / PlainBlock (Layer subclass)
│   ├── models.py        # resnet18/34/50, resnet20/56, plain20/56
│   ├── data.py          # tf.data CIFAR pipeline
│   └── export.py        # SavedModel / TFLite (fp16, int8) export + eval
├── train.py             # 학습 + callbacks + 결과 json 저장
├── compare_degradation.py  # Plain vs ResNet error curve (Fig.6)
├── tests/test_resnet.py
└── .github/workflows/ci.yml
```

## 5. 실행 방법

```bash
pip install -r requirements.txt

# 1) degradation 실험: Plain vs Residual
python train.py --model plain20  --epochs 180
python train.py --model plain56  --epochs 180
python train.py --model resnet20 --epochs 180 --mixed-precision
python train.py --model resnet56 --epochs 180 --mixed-precision
python compare_degradation.py --out degradation.png

# 2) 경량화
python -m resnet.export --model runs/resnet56_cifar10/best.keras --quant int8 --eval

# 3) 테스트
pytest -q
```

## 6. 실험 계획 및 결과

> 수치는 **직접 실행 후 기록**합니다. (임의의 수치를 적지 않습니다)

**(1) Degradation 재현 – CIFAR-10 test error**

| 모델 | 깊이 | Params | Test Error (%) |
|---|---|---|---|
| Plain-20 | 20 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| Plain-56 | 56 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| ResNet-20 | 20 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| ResNet-56 | 56 | 직접 실행 후 기록 | 직접 실행 후 기록 |

기대 결과(논문): Plain은 56층이 20층보다 오히려 error가 높고, ResNet은 깊어질수록 error가 감소.

**(2) 경량화 – ResNet-56**

| 포맷 | 모델 크기 | Accuracy | CPU Latency |
|---|---|---|---|
| Keras FP32 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| TFLite FP16 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |
| TFLite INT8 | 직접 실행 후 기록 | 직접 실행 후 기록 | 직접 실행 후 기록 |

## 7. 배운 점

- Keras로 CNN·BatchNormalization·콜백(EarlyStopping, ReduceLROnPlateau, ModelCheckpoint)·VGG16 전이학습을 공부하면서 "왜 VGG처럼 단순히 깊게 쌓으면 안 되는가"가 궁금했고, 그 답인 ResNet을 Functional API가 아닌 **Layer 서브클래싱**으로 직접 구현하며 shortcut의 역할을 실험으로 확인하도록 설계했습니다.
- 학습만 하고 끝나는 것이 아니라 TFLite INT8 양자화까지 연결해 **모델 크기·정확도·지연시간의 trade-off**를 측정하는 흐름을 만들었습니다.

## References
- He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385)
- He et al., *Identity Mappings in Deep Residual Networks*, ECCV 2016
- Ioffe & Szegedy, *Batch Normalization*, ICML 2015
- TensorFlow Model Optimization – Post-training quantization
