from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt
import numpy as np
from cvxopt import matrix, solvers

class LinearSVM:
    def __init__(self, lr=0.01, C=1.0, n_iter=1000):
        self.lr = lr            # 학습률
        self.C = C              # 힌지 손실 패널티 계수
        self.n_iter = n_iter    # 학습 횟수(= epoch)

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.w = np.zeros(n_features)
        self.b = 0.0

        # TODO: 경사하강법 반복문
        for i in range(self.n_iter):
            for idx, x_i in enumerate(X):
                condition = y[idx] * (self.w.dot(x_i) + self.b) >= 1
                if condition:
                    grad_w = self.w
                    grad_b = 0
                else:
                    grad_w = self.w - self.C * y[idx] * x_i
                    grad_b = - self.C * y[idx]

                self.w -= self.lr * grad_w
                self.b -= self.lr * grad_b

    def project(self, X):
        # decision function: w·x + b
        return X.dot(self.w) + self.b

    def predict(self, X):
        return np.sign(self.project(X))

class KernelSVM:
    def __init__(self, C=1.0, kernel='rbf', gamma=None, degree=3):
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree

    def _kernel(self, X, Y):
        if self.kernel == 'linear':
            return X.dot(Y.T)
        if self.kernel == 'poly':
            return (X.dot(Y.T) + 1) ** self.degree
        if self.kernel == 'rbf':
            if self.gamma is None:
                self.gamma = 1.0 / X.shape[1]
            # pairwise squared dist
            dist2 = np.sum(X**2,1)[:,None] + np.sum(Y**2,1)[None,:] - 2*X.dot(Y.T)      # (X - Y)^2로 거리의 제곱 계산
            return np.exp(-self.gamma * dist2)

    def fit(self, X, y):
        # 1) 초기 설정: 샘플 개수 n, Gram(커널) 행렬 K 계산
        n = X.shape[0]        
        # X.shape = (n, d) 이므로 n은 샘플 수
        K = self._kernel(X, X)
        # K[i,j] = K(x_i, x_j) (n×n 행렬)

        # 2) QP(이차 계획) 문제 설정
        #   max   1^T α  –  ½ α^T (Y K Y) α
        #   s.t.  0 ≤ α_i ≤ C,    y^T α = 0
        #
        # cvxopt 형식: min ½ α^T P α + q^T α  s.t.  G α ≤ h,  A α = b

        # (2-1) 이차항 P = Y K Y
        P = matrix(np.outer(y, y) * K)
        # np.outer(y,y) 는 y_i * y_j 행렬, *K 로 element-wise 곱

        # (2-2) 1차항 q = -1
        q = matrix(-np.ones(n))
        # q[i] = -1 이므로 q^T α = -∑ α_i

        # (2-3) 부등식 G α ≤ h 으로 0 ≤ α ≤ C 제약 표현
        #     -α ≤ 0  와  α ≤ C
        G = matrix(np.vstack((-np.eye(n), np.eye(n))))
        #   위쪽 -I  : -α ≤ 0 
        #   아래쪽 +I :  α ≤ C  
        h = matrix(np.hstack((np.zeros(n), np.ones(n)*self.C)))
        #   위쪽 0  (크기 n) 
        #   아래쪽 C (크기 n)

        # (2-4) 등식 A α = b 로 ∑ y_i α_i = 0 표현
        A = matrix(y.astype(float), (1, n))
        #   1×n 행렬 [y_1, y_2, …, y_n]
        b = matrix(0.0)
        #   스칼라 0

        # 3) QP 풀기
        sol = solvers.qp(P, q, G, h, A, b)
        # sol['x'] 에 α 벡터가 저장
        alphas = np.ravel(sol['x'])
        # 1차원 NumPy 배열로 추출

        # 4) 서포트 벡터 추출 및 b(절편) 계산
        # (4-1) α > 0 인 인덱스만 서포트 벡터
        sv = alphas > 1e-5           
        self.alphas = alphas[sv]     
        # 실제 α_i 값들
        self.sv_X    = X[sv]         
        # 대응하는 입력 벡터들
        self.sv_y    = y[sv]         
        # 대응하는 레이블들

        # (4-2) b 계산: 모든 SV에 대해 y_i - ∑_j α_j y_j K(x_j, x_i) 의 평균
        K_sv = K[sv][:, sv]          
        # SV끼리의 Gram 행렬 (m×m)
        self.b = np.mean(
            self.sv_y 
            - np.sum((self.alphas * self.sv_y)[:, None] * K_sv, axis=0)
        )
        # 각 i에 대해:
        #   b_i = y_i - ∑_j α_j y_j K(x_j, x_i)
        # 평균을 내서 안정화

    
    def project(self, X):
        K = self._kernel(X, self.sv_X)
        return np.dot(K, self.alphas * self.sv_y) + self.b

    def predict(self, X):
        return np.sign(self.project(X))




# 2종류, 2차원, 선형 분리 가능 데이터
X, y = make_blobs(n_samples=200, centers=2, n_features=2, random_state=42)
y = 2*y - 1  # {0,1} → {-1,+1}

plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', edgecolor='k')
plt.title("Linearly separable data")
plt.show()

# svm = LinearSVM(lr = 0.001, C = 1.0, n_iter = 1000)
# svm.fit(X, y)
svm_k = KernelSVM(C=1.0, kernel='rbf', gamma=0.5)
svm_k.fit(X, y)
preds = svm_k.predict(X)


# 결정 경계 시각화
xx = np.linspace(X[:,0].min()-1, X[:,0].max()+1, 100)
yy = np.linspace(X[:,1].min()-1, X[:,1].max()+1, 100)
YY, XX = np.meshgrid(yy, xx)
grid = np.c_[XX.ravel(), YY.ravel()]
Z = svm_k.project(grid).reshape(XX.shape)

plt.contourf(XX, YY, Z, levels=[-np.inf, 0, np.inf], alpha=0.2, colors=['blue','red'])
plt.scatter(X[:,0], X[:,1], c=y, cmap='bwr', edgecolor='k')
plt.title("SVM Decision Boundary")
plt.show()