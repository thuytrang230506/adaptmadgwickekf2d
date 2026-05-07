import numpy as np
import math

class AdaptiveMadgwick:
    def __init__(self, beta_base=0.033, freq=100.0):
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.beta_base = beta_base
        self.beta_min = 0.005
        self.beta_max = 0.15
        self.dt = 1.0 / freq
        self.current_beta = beta_base

    def _adapt_beta(self, ax, ay, az):
        a_mag = np.sqrt(ax**2 + ay**2 + az**2)
        # Deviation từ 1g -> biết có chuyển động tịnh tiến
        dev = abs(a_mag - 1.0)
        alpha = min(dev / 0.3, 1.0) # normalize đến threshold 0.3g
        # Khi chuyển động -> tin gyro hơn -> beta nhỏ lại
        self.current_beta = self.beta_min + (1.0 - alpha) * (self.beta_max - self.beta_min)
        return self.current_beta

    def update(self, gx, gy, gz, ax, ay, az):
        beta = self._adapt_beta(ax, ay, az)
        q0, q1, q2, q3 = self.q

        norm = math.sqrt(ax**2 + ay**2 + az**2)
        if norm == 0:
            return self.q
        ax, ay, az = ax/norm, ay/norm, az/norm

        _2q0, _2q1, _2q2, _2q3 = 2*q0, 2*q1, 2*q2, 2*q3
        _4q0, _4q1, _4q2 = 4*q0, 4*q1, 4*q2
        _8q1, _8q2 = 8*q1, 8*q2
        q0q0, q1q1, q2q2, q3q3 = q0*q0, q1*q1, q2*q2, q3*q3

        s0 = _4q0*q2q2 + _2q2*ax + _4q0*q1q1 - _2q1*ay
        s1 = _4q1*q3q3 - _2q3*ax + 4*q0q0*q1 - _2q0*ay - _4q1 + _8q1*q1q1 + _8q1*q2q2 + _4q1*az
        s2 = 4*q0q0*q2 + _2q0*ax + _4q2*q3q3 - _2q3*ay - _4q2 + _8q2*q1q1 + _8q2*q2q2 + _4q2*az
        s3 = 4*q1q1*q3 - _2q1*ax + 4*q2q2*q3 - _2q2*ay

        sn = 1.0 / math.sqrt(s0**2 + s1**2 + s2**2 + s3**2)
        s0, s1, s2, s3 = s0*sn, s1*sn, s2*sn, s3*sn

        qd0 = 0.5 * (-q1*gx - q2*gy - q3*gz) - beta*s0
        qd1 = 0.5 * (q0*gx + q2*gz - q3*gy) - beta*s1
        qd2 = 0.5 * (q0*gy - q1*gz + q3*gx) - beta*s2
        qd3 = 0.5 * (q0*gz + q1*gy - q2*gx) - beta*s3

        q0 += qd0 * self.dt
        q1 += qd1 * self.dt
        q2 += qd2 * self.dt
        q3 += qd3 * self.dt

        qn = 1.0 / math.sqrt(q0**2 + q1**2 + q2**2 + q3**2)
        self.q = np.array([q0*qn, q1*qn, q2*qn, q3*qn])
        return self.q

    def get_euler(self):
        q0, q1, q2, q3 = self.q
        roll = math.atan2(2*(q0*q1 + q2*q3), 1 - 2*(q1**2 + q2**2)) * 180 / math.pi
        pitch = math.asin(max(-1.0, min(1.0, 2*(q0*q2 - q3*q1)))) * 180 / math.pi
        yaw = math.atan2(2*(q0*q3 + q1*q2), 1 - 2*(q2**2 + q3**2)) * 180 / math.pi
        return roll, pitch, yaw

class EKF2D:
    def __init__(self, dt, sigma_q_angle=0.001, sigma_q_bias=0.0001, sigma_r=0.05):
        self.dt = dt
        self.x = np.array([0.0, 0.0]) # State: [angle, gyro_bias]
        self.P = np.eye(2)
        self.Q = np.array([[sigma_q_angle**2, 0], 
                           [0, sigma_q_bias**2]])
        self.R = np.array([[sigma_r**2]])

    def predict(self, gyro_raw):
        ang, bias = self.x
        omega = gyro_raw - bias
        
        # State transition
        self.x[0] = ang + omega * self.dt
        
        # Jacobian F
        F = np.array([[1.0, -self.dt], 
                      [0.0, 1.0]])
        
        # Predict Error Covariance: P = F*P*F^T + Q
        self.P = F @ self.P @ F.T + self.Q

    def update(self, angle_meas):
        H = np.array([[1.0, 0.0]])
        
        # Innovation covariance: S = H*P*H^T + R
        S = H @ self.P @ H.T + self.R
        
        # Kalman Gain: K = P*H^T*S^-1
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # Update state: x = x + K*y
        y = angle_meas - (H @ self.x)[0]
        self.x = self.x + (K @ np.array([y])).flatten()
        
        # Update covariance: P = (I - K*H)*P
        I = np.eye(2)
        self.P = (I - K @ H) @ self.P
        
        return self.x[0]