import numpy as np
import matplotlib.pyplot as plt

def psi(n,x):
    return np.sqrt(2)*np.sin(n*np.pi*x)

N_x = 1000
N_k = 50
x = np.linspace(0,1,N_x)
Psi = (psi(1,x)+psi(3,x)+psi(5,x))/np.sqrt(3)

Psi_k = np.fft.fft(Psi, N_k)
p_k = 2*np.pi*np.fft.fftfreq(N_k, d=x[1]-x[0])

Psi_shifted = np.fft.fftshift(Psi_k)
p_k_shifted = np.fft.fftshift(p_k)

fig, axes = plt.subplots(1, 2, figsize=(12,4))

# 位置空间
axes[0].plot(x, np.abs(Psi), label=r"$|\psi(x)|$")
axes[0].set_xlabel("x")
axes[0].set_ylabel("Psi")
axes[0].set_title("Position space")
axes[0].legend()

# 动量空间
axes[1].plot(p_k_shifted, np.abs(Psi_shifted), label=r"$|\psi(p)|$")
axes[1].set_xlabel("p")
axes[1].set_ylabel("Psi_k")
axes[1].set_title("Momentum space")
axes[1].legend()

plt.tight_layout()
plt.show()