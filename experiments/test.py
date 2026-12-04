from scipy.io import loadmat
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.animation import FuncAnimation

def load_snapshot(index): #for one second visualisation 
    path = f"dataset/Case1_Gradient/t={index:06d}.mat"

    data = loadmat(path)
    vel = data["vel"]

    u = vel["u"][0, 0] * 0.01
    v = vel["v"][0, 0] * 0.01
    w = vel["w"][0, 0] * 0.01

    return u, v, w

start_frame = 1
end_frame = 200 #our sampling is 200hz so from 1 to 200 its actually one second of animation

frames = np.arange(start_frame , end_frame +1)

#creating fixed color scale

cmap = plt.get_cmap("viridis")
norm = Normalize(vmin=0 , vmax= 2 , clip =True)

'''t
The raw u,v,w values are displacement values , as the
dataset itself mentions that so to get velocity out of
it we need to multiply 0.01 because the time window
it was recorded is 0.005 seconds because acc to dataset it
says that 80 pixels correspond to 4mm in physical experiment
so its 0.004/80 which is 0.00005 m/pixel , the time
interval us 0.005 seconds so 0.00005/0.005 gives 0.01
through which we can restore the velocity from displacment

'''

# Constructing our spatial coordinate grid
x = np.arange(15)
y = np.arange(15)
z = np.arange(15)

Z, X, Y = np.meshgrid(z, x, y, indexing="ij")

# Spatial subsampling for visual clarity
stride = 2
s = np.s_[::stride, ::stride, ::stride]

# Creating the 3D plotting environment
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection="3d")

ax.set_xlabel("X (mm)")
ax.set_ylabel("Y (mm)")
ax.set_zlabel("Z (mm)")

ax.set_box_aspect((1, 1, 1))

ax.set_xlim(0, 14)
ax.set_ylim(0, 14)
ax.set_zlim(0, 14)

# Fixed physical colour scale
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
fig.colorbar(sm, ax=ax, label="Speed (m/s)")


quiver = None

def update(frame):
    global quiver

    u, v, w = load_snapshot(frame)

    speed = np.sqrt(u**2 + v**2 + w**2)

    colors = cmap(norm(speed[s]))
    flat_colors = colors.reshape(-1, 4)
    arrow_colors = np.tile(flat_colors, (3, 1))

    if quiver is not None:
        quiver.remove()

    quiver = ax.quiver(
        X[s], Y[s], Z[s],
        u[s], v[s], w[s],
        length=2,
        normalize=False,
        colors=arrow_colors
    )

    time = (frame - 1) * 0.005

    ax.set_title(f"Butterfly | Time: {time:.3f} s")


ani = FuncAnimation(
    fig,
    update,
    frames=frames,
    interval=250,
    repeat=True,
    blit=False
)

plt.show()


