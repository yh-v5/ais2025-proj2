# 1. 개요

이 문서는 Fashion-MNIST 상의/하의 이진 분류 모델의 마지막 FC 레이어를 RRAM-IMC 상에서 시뮬레이션할 때, 제공된 파일들을 어떻게 해석하고 무엇을 계산해야 하는지 정리한 것이다. 전체 CNN은 이미 학습이 끝났고, RRAM-IMC는 마지막 FC 레이어 하나만 담당한다. 따라서 여기서 다루는 연산은 2×4 행렬-벡터 곱과 스케일, 바이어스 정도로 매우 작은 범위에 국한된다.

모델 구조를 간단히 요약하면, 28×28 Fashion-MNIST 이미지가 convolution 블록들을 거쳐 4차원 latent feature z = (z₀, z₁, z₂, z₃)로 압축되고, 마지막 FC 헤드가 이를 받아 2차원 logit (y₀, y₁)을 출력한다. RRAM-IMC는 이 마지막 레이어만 담당하므로, 실제로는 "4차원 입력 벡터 × 2×4 weight 행렬 + 바이어스" 연산 하나만 구현하면 된다.


# 2. 시뮬레이션 대상: 마지막 FC 레이어

마지막 FC 레이어는 CNN의 최종 분류기로, 4차원 실수 벡터 z를 2×4 weight 행렬 W와 2차원 바이어스 b에 통과시켜 2차원 logit y를 만든다.

  y = W z + b

여기서 y₀, y₁은 각각 상의와 하의·드레스에 대응하는 logit이다. RRAM-IMC는 weight 행렬 부분을 아날로그 MVM으로 구현하고, 바이어스는 디지털로 더한다.

실험에서 weight는 1bit, 입력 z는 4bit로 양자화했다. 학습이 끝난 FP32 weight의 절대값 최댓값을 scale_weight로 두고, 부호만 남긴 sign 행렬(±1)을 만든다. 입력 z는 scale_input을 기준으로 0~15 정수 코드로 양자화한다. 결과적으로 전체 연산은

  sign 행렬(±1) × 4bit 코드(0~15)

라는 정수 MVM에, scale_total = scale_weight × scale_input을 곱하고 바이어스를 더하는 형태가 된다. 이 scale_total은 head_1bit_weights.txt에 함께 기록되어 있다.


# 3. 입출력 표현과 비트 수

RRAM-IMC 구현 시 weight, input, output이 각각 몇 bit인지 명확히 해야 한다.

**Weight (1bit bipolar)**: head_1bit_weights.txt의 "Full sign matrix"는 2×4 크기이고 각 원소는 +1 또는 -1이다. 이는 FC weight를 최댓값(scale_weight)으로 정규화한 뒤 부호만 남긴 것이다. 소프트웨어 모델의 weight는 W_q = scale_weight × sign_matrix로 복원할 수 있다. RRAM-IMC에서는 이 sign_matrix를 differential pair로 매핑하여 ±1 weight를 구현한다.

**Input (4bit unsigned)**: tb_vectors_10.csv에는 실수형 z0, z1, z2, z3와 함께 정수형 z0_code, z1_code, z2_code, z3_code(0~15)가 들어 있다. 코드 생성 규칙은

  z_k_code ≈ round(z_k / scale_input), 이후 0~15 클리핑

이고, scale_input은 head_1bit_weights.txt에 있다. 소프트웨어는 z를 scale_input으로 나눈 뒤 반올림해 4bit 코드로 만들고, RRAM-IMC는 이 코드를 DAC로 전압 변환하여 crossbar 입력으로 사용한다.

**Output (정수 MVM → scale + bias)**: sign_matrix와 z_code로 정수 MVM을 수행하면

  s = sign_matrix × z_code

가 나온다. 소프트웨어 logit은

  y ≈ scale_total × s + b

이다. tb_vectors_10.csv와 test_vectors.csv의 y0, y1은 이미 바이어스까지 더해진 최종값이므로, RRAM-IMC 설계자는 자신의 MVM 결과에 scale_total을 곱하고 바이어스를 디지털로 더한 뒤 y0, y1과 비교하면 된다.


# 4. 예시: tb_vectors_10.csv의 첫 번째 샘플

tb_vectors_10.csv의 첫 번째 샘플(idx = 0)로 구체적인 계산 과정을 보자.

**입력 데이터**:
- z = (1.11, 35.70, 0.0, 0.0)
- z_code = (0, 11, 0, 0)
- y = (-20.886, -20.179)

**head_1bit_weights.txt 정보**:
- shape: 2×4
- scale_weight ≈ 0.6019
- scale_input ≈ 3.1365
- scale_total ≈ 1.8879
- sign_matrix:
  - row0: (-1, -1, +1, -1)
  - row1: (+1, -1, +1, -1)

**계산 과정**:

sign_matrix와 z_code로 정수 MVM을 수행하면

  s0 = (-1)×0 + (-1)×11 + (+1)×0 + (-1)×0 = -11
  s1 = (+1)×0 + (-1)×11 + (+1)×0 + (-1)×0 = -11

crossbar가 이상적으로 동작하면 두 출력 모두 -11이 나온다. 여기에 scale_total을 곱하면

  scale_total × s0 ≈ 1.8879 × (-11) ≈ -20.77
  scale_total × s1 ≈ 1.8879 × (-11) ≈ -20.77

tb_vectors_10.csv의 y0 ≈ -20.886, y1 ≈ -20.179과 약간 차이가 나는 것은 바이어스 때문이다. 추정된 바이어스는

  b ≈ (-0.12, +0.59)

이므로

  y0 ≈ -20.77 - 0.12 ≈ -20.89
  y1 ≈ -20.77 + 0.59 ≈ -20.18

로 CSV 값과 거의 완전히 일치한다. 검증 스크립트로 전체 샘플을 계산하면 최대 절대 오차가 10⁻⁶ 수준이므로, 제공된 파일만으로 마지막 FC 레이어를 완전히 재구성할 수 있다.

RRAM-IMC 설계자는 이 예시를 골든 기준으로 삼아, tb_vectors_10.csv의 z_code로 4bit 입력을 인가하고 sign_matrix로 MVM을 수행한 뒤, scale_total을 곱하고 바이어스를 더해 y0, y1과 비교하면 된다.


# 5. 정리

제공된 파일은 다음과 같다.

- **head_1bit_weights.txt**: 2×4 sign_matrix(±1), scale_weight, scale_input, scale_total
- **tb_vectors_10.csv**: 10개 샘플의 z, z_code, y
- **test_vectors.csv**: 더 많은 샘플의 z, y (필요시 z_code 재생성 가능)
- **head_1bit_weights.json, head_1bit_weights_rows.hex**: 같은 정보를 다른 형식으로

RRAM-IMC 설계자는 이 파일들만으로 "4차원 4bit 입력 → 2×4 1bit bipolar weight → 2차원 logit" 흐름을 재현할 수 있다. sign_matrix와 z_code로 정수 MVM을 먼저 계산하고, scale_total을 곱한 뒤 바이어스를 더해 y0, y1과 비교하면 된다. 이를 통해 소프트웨어 모델과 하드웨어 구현 간 일치성을 수치적으로 검증할 수 있다.


