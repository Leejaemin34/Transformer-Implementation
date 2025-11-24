#ref = https://emeraldgoose.github.io/pytorch/rnn-impl/

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torchvision import datasets, transforms

device = torch.device('cpu')
print(f"device: {device}")

#MODEL
class RNN(nn.Module):
    def __init__(self, x_dim = 784, h_dim = 256, y_dim = 10, layers = 1):
        super(RNN, self).__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.h_dim = h_dim
        self.layers = layers
        self.lin_1 = nn.Linear(x_dim, h_dim)
        self.h_lin = nn.Linear(h_dim, h_dim, bias = 0)
        self.full = nn.Linear(h_dim, y_dim)
        self.init_param()

    def init_param(self):
        nn.init.kaiming_normal_(self.lin_1.weight)
        nn.init.zeros_(self.lin_1.bias)
        nn.init.kaiming_normal_(self.h_lin.weight)
        nn.init.kaiming_normal_(self.full.weight)
        nn.init.zeros_(self.full.bias)
        
    def forward(self, x, hidden = None):
        B,T, H = x.shape
        if hidden is None:
            hidden = torch.zeros(B, self.h_dim, device = x.device)     #hidden 초기화
        outputs = []
        x_t, prev_h_t, h_t = [], [], []

        for t in range(T):
            net = x[:, t, :]
            x_t.append(net)
            prev_hidden = hidden
            net = self.lin_1(net)
            hidden = torch.tanh(net + self.h_lin(hidden))
            output = self.full(hidden)
            outputs.append(output)
            prev_h_t.append(prev_hidden)
            h_t.append(hidden)

        caches = (x_t, prev_h_t, h_t)
        outputs = torch.stack(outputs, dim = 1)

        return outputs, caches

    def backward(self, y, outputs, caches):                   #forward 연산과정을 거꾸로 따라가면서 오차를 분배
        x_t, prev_h_t, h_t = caches
        B, T, _ = outputs.shape
        grads = {
            'W_hy': torch.zeros_like(self.full.weight),
            'W_hh': torch.zeros_like(self.h_lin.weight),
            'W_xh': torch.zeros_like(self.lin_1.weight),
            'b_h': torch.zeros_like(self.lin_1.bias),
            'b_y': torch.zeros_like(self.full.bias)
        }

        d_h_next = torch.zeros(B, self.h_dim, device = outputs.device) #출력층의 미래 오차는 0

        for t in reversed(range(T)):
            myy = outputs[:, t, :]
            yy = y[:, t, :]
            d_o = myy - yy

            grads['W_hy'] += d_o.T @ h_t[t]
            grads['b_y'] += d_o.sum(axis=0)

            #출력층과 미래로부터 온 오차를 합산
            d_h = (d_o @ self.full.weight) + d_h_next         #오차에 가중치를 곱해서 가중치가 큰 하이퍼 파라미터에 오차에 대해 큰 책임을 줌

            #tanh 활성화 함수의 미분 적용
            d_affine = (1 - h_t[t]**2) * d_h

            #W_hh, W_xh, b_h의 그래디언트 누적
            grads['W_hh'] += d_affine.T @ prev_h_t[t]
            grads['W_xh'] += d_affine.T @ x_t[t]
            grads['b_h'] += d_affine.sum(axis=0)
    
            #d_h_next 업데이트 (다음 루프를 위해)
            d_h_next = d_affine @ self.h_lin.weight.T

        return grads


# ===================================================================
# 2. 검증을 위한 가상 데이터 및 파라미터 설정   
# ===================================================================
# 하이퍼파라미터
BATCH_SIZE = 32
SEQ_LENGTH = 50  # 10개의 타임스텝을 가진 시퀀스
INPUT_DIM = 5    # 각 타임스텝의 입력은 5차원 벡터
HIDDEN_DIM = 64
OUTPUT_DIM = 2   # 최종 출력은 2차원 (분류 문제 가정)
LEARNING_RATE = 0.001
EPOCHS = 100

# 가상 데이터 생성 (Dummy Data)
# x_dummy: RNN에 입력될 시계열 데이터
# Shape: (Batch Size, Sequence Length, Input Dim) -> 예: (32, 10, 5)
# 랜덤한 값으로 채워진 텐서를 생성합니다.
x_dummy = torch.randn(BATCH_SIZE, SEQ_LENGTH, INPUT_DIM)

# y_dummy: 모델이 예측해야 할 정답 레이블 (초기화)
# Shape: (Batch Size, Sequence Length, Output Dim) -> 예: (32, 10, 2)
y_dummy = torch.zeros(BATCH_SIZE, SEQ_LENGTH, OUTPUT_DIM)

# 데이터 라벨링 로직 시작
for i in range(BATCH_SIZE): 
    # [중요] 각 배치(샘플)가 시작될 때마다 누적 합계를 0으로 리셋합니다.
    # 이는 RNN의 Hidden State가 시퀀스 시작 시 초기화되는 것과 같은 원리입니다.
    cumulative_sum = 0 
    
    for t in range(SEQ_LENGTH): 
        # [핵심 로직] 현재 시점(t)의 입력 벡터 합을 '과거의 누적 값'에 더합니다.
        # 즉, 현재의 정답을 알기 위해서는 과거의 데이터(cumulative_sum)를 기억하고 있어야 합니다.
        cumulative_sum += torch.sum(x_dummy[i, t, :]) 

        # 라벨링: 원-핫 인코딩 (One-hot Encoding) 방식 사용
        if cumulative_sum > 0:
            # 누적 합이 양수일 경우: 첫 번째 클래스([1, 0])로 정답 설정
            y_dummy[i, t, :] = torch.tensor([1.0, 0.0])
        else:
            # 누적 합이 음수일 경우: 두 번째 클래스([0, 1])로 정답 설정
            y_dummy[i, t, :] = torch.tensor([0.0, 1.0])

# ===================================================================
# 3. 모델, 손실 함수, 옵티마이저 생성
# ===================================================================
# 모델 인스턴스 생성
model = RNN(x_dim=INPUT_DIM, h_dim=HIDDEN_DIM, y_dim=OUTPUT_DIM)

# 손실 함수 정의 (backward를 MSE 기준으로 구현했으므로 MSELoss 사용)
criterion = nn.MSELoss()

# Adam 옵티마이저 생성 (모델의 파라미터를 넘겨줌)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# backward에서 계산한 그래디언트 이름과 실제 모델 파라미터 이름을 매핑
# 이 부분이 직접 구현한 backward와 PyTorch 옵티마이저를 연결하는 핵심
param_map = {
    'W_xh': 'lin_1.weight',
    'b_h':  'lin_1.bias',
    'W_hh': 'h_lin.weight',
    'W_hy': 'full.weight',
    'b_y':  'full.bias',
}

print("===== 학습 시작 =====")
print("손실(Loss)이 점차 감소하면, 직접 구현한 역전파가 올바르게 동작하는 것입니다.")

# ===================================================================
# 4. 학습 루프 실행
# ===================================================================

for epoch in range(EPOCHS):
    # 1. 순전파 (Forward Pass)
    outputs, caches = model.forward(x_dummy)

    # 2. 손실 계산 (Loss Calculation)
    loss = criterion(outputs, y_dummy)
    
    # 3. 역전파 (Backward Pass) - 직접 구현한 메서드 호출
    grads = model.backward(y_dummy, outputs, caches)

    # 4. 그래디언트 수동 할당 (CRITICAL STEP!)
    # 옵티마이저가 사용할 수 있도록, 계산된 그래디언트를 모델 파라미터의 .grad 속성에 직접 넣어줌
    with torch.no_grad(): # 이 블록 내에서는 자동 미분 계산을 하지 않음
        for name, param in model.named_parameters():
            for grad_key, param_name in param_map.items():
                if name == param_name:
                    param.grad = grads[grad_key]
                    break
    
    # 5. 파라미터 업데이트 (Optimizer Step)
    # Adam 옵티마이저가 .grad 속성을 보고 파라미터를 업데이트함
    optimizer.step()

    # 6. 그래디언트 초기화 (Zero Gradients)
    # 다음 루프를 위해 .grad 속성을 깨끗하게 비움
    optimizer.zero_grad()

    # 10번 에포크마다 손실 출력
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.6f}")

print("===== 학습 종료 =====")
