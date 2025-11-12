class PID:
    def __init__(self, kp, ki, kd, setpoint=0.0):
        self.kp, self.ki, self.kd, self.setpoint = kp, ki, kd, setpoint
        self._integ = 0.0
        self._prev = None

    def update(self, measurement, dt):
        error = self.setpoint - measurement
        self._integ += error * dt
        if self._prev is None or dt <= 0:
            deriv = 0.0
        else:
            deriv = (error - self._prev) / dt
        self._prev = error
        control = self.kp * error + self.ki * self._integ + self.kd * deriv
        return control, error, self._integ, deriv
