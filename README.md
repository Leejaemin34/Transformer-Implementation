# Transformer-Implementation

1단계: 기본 딥러닝 및 시퀀스 이해
• Feedforward NN 복습: 다층 퍼셉트론(MLP) 구현 및 분류 문제 실습 (MNIST 같은 간단한 데이터셋)
• Sequence 데이터의 특성: 시계열/자연어와 같은 순차적 데이터에서의 입력과 출력 개념 정리
• Vanilla RNN 구현: 직접 forward, backward (BPTT 포함) 구현

체크포인트: "RNN이 왜 장기 의존성을 잘 학습하지 못하는지" (기울기 소실/폭발시연)

2단계: 개선된 순환 신경망
• LSTM 셀 직접 구현: 게이트 구조(f, i, o gate)를 코드로 작성해보기
• GRU 구현: LSTM과의 차이 비교 (파라미터 수, 학습 속도 등)
• 실험 미션: RNN vs LSTM vs GRU 성능 비교 (간단한 Text generation)

체크포인트: "LSTM/GRU가 어떻게 장기 의존성을 완화하는지"

3단계: 시퀀스 모델링의 확장
• Seq2Seq 기본 구조 구현: Encoder-Decoder RNN 기반 번역 모델 구현 (ex: 영어→ 프랑스어 toy dataset)
• Attention 기초 도입: Bahdanau 개념 공부 구현

체크포인트: "Attention이 Seq2Seq의 한계를 어떻게 극복하는가"

4단계: 트랜스포머로 중간 단계
• Self-Attention 개념: Query, Key, Value 연산 수식 직접 계산 (작은 toy example로행렬 연산 보여주기)
• Multi-Head Attention 구현
• Positional Encoding 원리 및 시각화

체크포인트: "순환 구조 없이 병렬적으로 시퀀스를 학습할 수 있음을 이해"

5단계: 트랜스포머 구현 (최종 목표)
• Encoder-Decoder Transformer 구현 (논문 따라가기: Attention is all you need)
• Mini Task: 작은 번역 데이터셋에서 학습 → 성능 확인
• 모듈화: (1) Embedding + Positional Encoding, (2) Multi-Head Attention, (3)Feedforward, (4) LayerNorm, (5) Residual Connection

최종 미션: “논문 구조 그대로 트랜스포머를 구현하고 결과 확인”