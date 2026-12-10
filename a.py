# —— 상위 gradient 합치기 ——
dh_current = dh_seq[t] + dh_next          # 은닉 상태 gradient 합: δh_t (from time-t) + δh_{t} (from t+1)
dc_current = dc_next                      # 셀 상태 gradient: δc_t (from t+1)

# —— 출력 게이트 (Eq1, Eq1’) ——
d_o  = dh_current * np.tanh(c_next)       # δo_t  = δh_t ⊙ tanh(c_t)                         ↔ Eq1
da_o = d_o * o_t * (1 - o_t)              # δa^o_t = δo_t ⊙ o_t ⊙ (1 - o_t)                  ↔ Eq1’

# —— 셀 상태 전체 gradient 합산 (Eq2) ——
dc_tot = dc_current \
       + dh_current * o_t * (1 - np.tanh(c_next)**2)
                                           # \bar c_t = δc_t + δh_t ⊙ o_t ⊙ (1 - tanh²(c_t))  ↔ Eq2

# —— 포겟 게이트 (Eq3, Eq3’) ——
df   = dc_tot * c_prev                    # δf_t  = \bar c_t ⊙ c_{t-1}                       ↔ Eq3
da_f = df * f_t * (1 - f_t)               # δa^f_t = δf_t ⊙ f_t ⊙ (1 - f_t)                  ↔ Eq3’

# —— 입력 게이트 (Eq4, Eq4’) ——
di   = dc_tot * c_tilde                   # δi_t  = \bar c_t ⊙ \tilde c_t                    ↔ Eq4
da_i = di * i_t * (1 - i_t)               # δa^i_t = δi_t ⊙ i_t ⊙ (1 - i_t)                  ↔ Eq4’

# —— 셀 후보 (Eq5, Eq5’) ——
dc_til = dc_tot * i_t                     # δ\tilde c_t = \bar c_t ⊙ i_t                     ↔ Eq5
da_c   = dc_til * (1 - c_tilde**2)        # δa^c_t      = δ\tilde c_t ⊙ (1 - \tilde c_t²)    ↔ Eq5’

# —— 파라미터별 gradient (Eq parameter grads) ——
grads['W_o'] += da_o   @ x_t.T            # ∂L/∂W_o = δa^o_t · x_tᵀ                          ↔ Eq6-Wₒ
grads['U_o'] += da_o   @ h_prev.T         # ∂L/∂U_o = δa^o_t · h_{t-1}ᵀ                      ↔ Eq6-Uₒ
grads['b_o'] += np.sum(da_o, axis=1, keepdims=True)
                                          # ∂L/∂b_o = Σ δa^o_t                              ↔ Eq6-bₒ
# (이하 W_f, U_f, b_f / W_i, U_i, b_i / W_c, U_c, b_c 도 동일한 형태)

# —— 하위로 전파되는 gradient (Eq6) ——
dx_seq[t] = (
    self.params['W_f'].T @ da_f
  + self.params['W_i'].T @ da_i
  + self.params['W_c'].T @ da_c
  + self.params['W_o'].T @ da_o
)                                         # δx_t      = Σ W_*ᵀ δa^*_t                     ↔ Eq6-dx

dh_next = (
    self.params['U_f'].T @ da_f
  + self.params['U_i'].T @ da_i
  + self.params['U_c'].T @ da_c
  + self.params['U_o'].T @ da_o
)                                         # δh_{t-1}  = Σ U_*ᵀ δa^*_t                     ↔ Eq6-dh

dc_next = dc_tot * f_t                    # δc_{t-1}  = \bar c_t ⊙ f_t                      ↔ Eq6-dc
