std_dev = 1/3
tg = 4 * std_dev
amplitude = np.pi
t = np.linspace(0, tg, 1000)

pulse = Pulse(tg, std_dev, amplitude)
omega_t = pulse.Gaussian(t)

plt.figure(figsize=(9,9))
plt.plot(t, omega_t)
plt.show()

def test_function():

    std_dev = 1 / 3
    tg = 4 * std_dev
    amplitude = np.pi
    t = np.linspace(0, tg, 1000)
    pulse = Pulse(tg, std_dev, amplitude)
    omega_t = pulse.Gaussian(t)

    assert pulse.Gaussian(0) == 0
    assert pulse.Gaussian(tg) == 0

    area = simpson(omega_t, t)
    theta = 2 * np.pi * area
    assert  np.isclose(area, amplitude) # pulse area theorem

    # a lot of other asserts needed, after more code is developed
test_function()