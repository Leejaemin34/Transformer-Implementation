import torch
import torch.nn as nn
import torch.optim as optim

# ===================================================================
# 1. RNN 클래스: 가중치를 크게 초기화하는 메서드 추가
# ===================================================================
class RNN(nn.Module):
    def __init__(self, x_dim, h_dim, y_dim):
        super(RNN, self).__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.h_dim = h_dim
        self.lin_1 = nn.Linear(x_dim, h_dim)
        self.h_lin = nn.Linear(h_dim, h_dim, bias=False)
        self.full = nn.Linear(h_dim, y_dim)
        self.init_param()

    def init_param(self):
        nn.init.kaiming_normal_(self.lin_1.weight)
        nn.init.zeros_(self.lin_1.bias)
        nn.init.kaiming_normal_(self.h_lin.weight)
        nn.init.kaiming_normal_(self.full.weight)
        nn.init.zeros_(self.full.bias)
    
    #기울기 폭주를 유발하기 위해 가중치 초기화
    def init_param_explode(self):
        """순환 가중치(W_hh)를 -3.0 ~ 3.0 사이의 큰 값으로 초기화합니다."""
        print("순환 가중치(W_hh)를 -3.0에서 3.0 사이의 값으로 크게 초기화합니다.")
        nn.init.uniform_(self.h_lin.weight, -3.0, 3.0)
    
    def forward(self, x, hidden=None):
        B, T, _ = x.shape
        if hidden is None:
            hidden = torch.zeros(B, self.h_dim, device=x.device)
        outputs, x_s, prev_h_s, h_s = [], [], [], []
        for t in range(T):
            x_t = x[:, t, :]
            prev_hidden = hidden
            net = self.lin_1(x_t)
            hidden = torch.tanh(net + self.h_lin(prev_hidden))
            output = self.full(hidden)
            outputs.append(output)
            x_s.append(x_t)
            prev_h_s.append(prev_hidden)
            h_s.append(hidden)
        caches = (x_s, prev_h_s, h_s)
        outputs = torch.stack(outputs, dim=1)
        return outputs, caches

    def backward(self, outputs, y, caches):
        x_t, prev_h_t, h_t = caches
        B, T, _ = outputs.shape
        grads = {
            'W_hy': torch.zeros_like(self.full.weight),
            'W_hh': torch.zeros_like(self.h_lin.weight),
            'W_xh': torch.zeros_like(self.lin_1.weight),
            'b_h': torch.zeros_like(self.lin_1.bias),
            'b_y': torch.zeros_like(self.full.bias)
        }

        d_h_next = torch.zeros(B, self.h_dim, device = outputs.device) 

        for t in reversed(range(T)):
            myy_t = outputs[:, t, :]
            y_t = y[:, t, :]
            d_o = myy_t - y_t

            # W_hy 그래디언트 (수정 완료된 버전)
            grads['W_hy'] += d_o.T @ h_t[t]
            grads['b_y'] += d_o.sum(axis=0)

            # 출력층과 미래로부터 온 오차를 합산
            d_h = (d_o @ self.full.weight) + d_h_next 
            
            # tanh 활성화 함수의 미분 적용
            d_affine = (1 - h_t[t]**2) * d_h

            # ==================== BUG FIX (W_hh, W_xh) ====================
            # 올바른 그래디언트 계산: (출력 그래디언트).T @ (입력)
            
            # grads['W_hh'] += prev_h_t[t].T @ d_affine  <-- BUG
            grads['W_hh'] += d_affine.T @ prev_h_t[t] # <-- FIX

            # grads['W_xh'] += x_t[t].T @ d_affine      <-- BUG
            grads['W_xh'] += d_affine.T @ x_t[t]      # <-- FIX
            
            grads['b_h'] += d_affine.sum(axis=0)
            # ============================================================
    
            # d_h_next 업데이트 (다음 루프를 위해)
            d_h_next = d_affine @ self.h_lin.weight.T

        return grads

# ===================================================================
# 2. 파라미터 및 데이터 설정
# ===================================================================
BATCH_SIZE = 32
SEQ_LENGTH = 15  # 시퀀스 길이를 약간 늘려 효과를 극대화
INPUT_DIM = 5
HIDDEN_DIM = 64
OUTPUT_DIM = 2
LEARNING_RATE = 0.001
EPOCHS = 50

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
# 3. 모델 생성 및 학습 루프
# ===================================================================
model = RNN(x_dim=INPUT_DIM, h_dim=HIDDEN_DIM, y_dim=OUTPUT_DIM)
model.init_param_explode()  # <-- 폭주를 유발하는 가중치 초기화 메서드 호출!

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
param_map = {
    'W_xh': 'lin_1.weight', 'b_h': 'lin_1.bias', 'W_hh': 'h_lin.weight',
    'W_hy': 'full.weight', 'b_y': 'full.bias',
}

print("===== 기울기 폭주(Exploding Gradients) 시연 시작 =====")
print("순환 가중치(W_hh)의 그래디언트 크기(g_Whh)가 비정상적으로 커지는 것을 확인하세요.")

for epoch in range(EPOCHS):
    outputs, caches = model.forward(x_dummy)
    loss = criterion(outputs, y_dummy)
    grads = model.backward(outputs, y_dummy, caches)

    # --- 그래디언트 크기(Norm)를 추적하여 출력 --- #
    # torch.norm은 텐서의 전체 크기를 하나의 숫자로 나타냅니다.
    whh_grad_norm = torch.norm(grads['W_hh'])

    with torch.no_grad():
        for name, param in model.named_parameters():
            for grad_key, param_name in param_map.items():
                if name == param_name:
                    param.grad = grads[grad_key]
                    break
    
    # 참고: 실제 학습에서는 이 지점에서 기울기 클리핑을 수행하여 폭주를 막습니다.
    # torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    
    optimizer.step()
    optimizer.zero_grad()

    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {loss.item():.6f}, |g_Whh|: {whh_grad_norm:.2f}")

    # 손실이 무한대(inf)나 NaN(Not a Number)이 되면 학습을 중단
    if torch.isinf(loss) or torch.isnan(loss):
        print("\n손실(Loss)이 발산했습니다! 기울기 폭주가 발생했습니다.")
        break

print("===== 학습 종료 =====")