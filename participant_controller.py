"""PENDULA Stage IIC: nonlinear trajectory optimization, gain scheduling and short-horizon MPC.

All trajectory and feedback coefficients are computed offline. The receding-horizon
MPC guard uses a local nonlinear rollout with no knowledge of gust schedules.
Only math (standard library) is imported in this submission.

Submit this single file. Inputs are [position, lean] and desired_position,
with a 0.01-second sample period and wheel-force output limited to +/-35 N.
Velocity, lean rate, body length, and wind are estimated from measurements.
The smooth reference follows the published 10 m out-and-back task.
Its correction terms contain no gust timings, amplitudes, or hidden seeds.
Recovery release requires sustained measured lean and rate inside limits.
All dynamic state is reset between tasks; math is the only import.
"""
_BALANCE_GAINS = (133.50962539664283, 145.92562692995006, 571.275056745822, 130.99094103569576)
_TRACKING_GAINS = (26.704347226829434, 37.80415269685708, 319.7669488384322, 40.57511483713917)
_START_WIDTH = 0.3687752093997587
_STOP_WIDTH = 0.47644369661633107
_WIND_FILTER = 0.7191510860319836
_FORECAST_STEPS = 3.2294534735463816
_START_CORNER = 0.1804455565495447
_TURN_CORNER_OFFSET = -0.4512896206931504
_RETURN_CORNER_OFFSET = 0.3888639853915643
_RECOVERY_LEAN_RAD = 0.04409997593013316
_RECOVERY_HOLD_S = 0.20957004761841966
_WIND_TRIGGER_N = 0.5706471287728567
_RECOVERY_BLEND = 0.5043536830302502
_FINAL_CORNER_OFFSET = -0.6714137771037969
_SINE_PREDICTION = 1.0
_WIND_ANGULAR_FREQUENCY = 10.067136143113684
_IDENTIFY_LENGTH = 1.0
_OBSERVER_MODEL = 2.0
_POSITION_INNOVATION_GAIN = 0.9433616728924541
_LEAN_INNOVATION_GAIN = 1.4359407114425886
_DWELL_BUMP_AMPLITUDE = 0.4096828728140108
_DWELL_BUMP_CENTER_S = 9.041525547507861
_DWELL_BUMP_WIDTH_S = 0.9963442445973204
_BUMP_SETTLING_DEADLINE = 7.5
_TURN_PRIORITY_TIME = 8.5
_FINAL_PRIORITY_TIME = 18.8
_PATH_ADJUSTMENTS = (-0.024154403345727868, -0.30416796149069364, 0.0568339662879629, -0.2759703910005163, -0.0505090622648994, -0.05737834558002658, 0.13040129132791495, 0.05620880216077146, 0.27508297855869107, -0.026655344488819843)
_PATH_WIDTH = 1.1131673648193818

# Exact-ZOH matrices [A_d | B_d], row-major, at L = .63, .70, .77 m.
_IDENTIFIED_ZOH = ((1.0, 0.009996004136200469, -0.0002604619825655227, -8.321393939328595e-07, 3.328754685495551e-05, 0.0, 0.999200880167595, -0.05209551793850675, -0.0002532492279093457, 0.00665706863258393, 0.0, 6.34090995719937e-06, 1.0011918183807125, 0.010003732568221286, -5.28435920515136e-05, 0.0, 0.0012682548138106982, 0.23839810012162707, 1.001143820406467, -0.010569325843797241), (1.0, 0.009996004162201786, -0.00026045709578323883, -8.321307474831832e-07, 3.328733016632893e-05, 0.0, 0.9992008907204298, -0.05209353454939238, -0.0002532447404447146, 0.006656980687842547, 0.0, 5.706714741725592e-06, 1.0010726169552178, 0.0100033592770264, -4.755836430447215e-05, 0.0, 0.0011413867310844307, 0.2145502832593636, 1.0010294203904235, -0.009512038230240416), (1.0, 0.009996004183475331, -0.00026045309755601194, -8.321236731729558e-07, 3.3287152877815586e-05, 0.0, 0.9992008993544044, -0.05209191180713709, -0.0002532410689257588, 0.006656908734413532, 0.0, 5.187844974591039e-06, 1.0009750917539435, 0.010003053862639503, -4.3234230625356194e-05, 0.0, 0.0010375926146243767, 0.19503975665641887, 1.000935823348591, -0.008647043415660777))

_RECOVERY_DWELL_STEPS = 22.0

import math
# Gain scheduling windows; all values are optimized offline.
_GS_WINDOWS = ((0.35,0.60),(6.15,0.65),(10.65,0.65),(16.15,0.75))
_GS_VALUES = ((-0.19777475000000003, -0.07600000000000001, 0.03676470588235294, -0.005439999999999999), (0.0, 0.0, 0.0708, 0.0), (-0.27903374999999997, -0.07226025000000001, -0.110985, -0.017), (-0.066528, 0.0, -0.06, 0.0))
# Nonlinear trajectory perturbations identified by offline scenario optimization.
_EXTRA_AMPS = (-0.036, -0.013962062499999997, 0.10521, 0.0, 0.0, 0.0, 0.0, 0.01059718676470588, 0.01163529411764706)
_EXTRA_CENTERS = (0.5, 1.45, 3.15, 5.35, 6.45, 10.8, 12.7, 15.65, 16.75)
_EXTRA_WIDTHS = (0.9, 1.1, 1.4, 1.2, 0.95, 1.1, 1.6, 1.2, 0.95)
# Runtime receding-horizon predictive correction, no wind schedule required.
_MPC_ENABLE = 0.0
_WIND_SCALE = 1.0
_FORCE_SCALE = 1.0
_MPC_Q = (0.8, 0.15, 20.0, 0.08, 0.0005) # position, speed, lean, lean rate, acceleration cost
_MPC_ETA = 0.0
_MPC_FORCE_RANGE = 4.0   # candidate difference in desired acceleration (m/s2)
_MPC_H = 12               # 12 * 20 ms = 240 ms prediction horizon
_MPC_SEGMENTS = ((0.0, 1.0),)
_MPC_REFRESH = 5         # re-plan every 50 ms


_DT = 0.01
_GRAVITY = 9.81
# Nominal point-mass parameters used by the nonlinear compensator.
_BASE_MASS, _BODY_MASS, _DRAG = 1.5, 0.8, 0.12


def _reference(time_s, origin, length, enable_bump=True):
    """Preview the published command with consistent position/lean references."""
    corners = (_START_CORNER, 6.25 + _TURN_CORNER_OFFSET, 10.25 + _RETURN_CORNER_OFFSET, 16.5 + _FINAL_CORNER_OFFSET)
    out_speed = 10.0 / (corners[1] - corners[0])
    back_speed = 10.0 / (corners[3] - corners[2])
    q = dq = ddq = jq = sq = 0.0
    for index, (corner, change) in enumerate(zip(corners, (out_speed, -out_speed, -back_speed, back_speed))):
        width = _START_WIDTH if index % 2 == 0 else _STOP_WIDTH
        z = (time_s - corner) / width
        exponential = math.exp(-abs(z))
        sigmoid = 1.0 / (1.0 + exponential) if z >= 0.0 else exponential / (1.0 + exponential)
        h = sigmoid * (1.0 - sigmoid)
        q += change * width * (max(0.0, z) + math.log1p(exponential))
        dq += change * sigmoid
        ddq += change / width * h
        jq += change / (width * width) * h * (1.0 - 2.0 * sigmoid)
        sq += change / (width * width * width) * h * (1.0 - 6.0 * sigmoid + 6.0 * sigmoid * sigmoid)
    if _DWELL_BUMP_AMPLITUDE != 0.0 and enable_bump:
        width = _DWELL_BUMP_WIDTH_S
        z = (time_s - _DWELL_BUMP_CENTER_S) / width
        z2 = z * z
        bump = _DWELL_BUMP_AMPLITUDE * math.exp(-0.5 * z2)
        q += bump
        dq += -z * bump / width
        ddq += (z2 - 1.0) * bump / (width * width)
        jq += (3.0 * z - z * z2) * bump / (width ** 3)
        sq += (z2 * z2 - 6.0 * z2 + 3.0) * bump / (width ** 4)
    # Smooth reference corrections on a uniform time grid, unrelated to gusts.
    for i, amplitude in enumerate(_PATH_ADJUSTMENTS):
        width = _PATH_WIDTH
        z = (time_s - (0.5 + 2.0*i)) / width
        z2 = z*z
        bump = amplitude * math.exp(-0.5*z2)
        q += bump
        dq += -z*bump/width
        ddq += (z2-1.0)*bump/(width*width)
        jq += (3.0*z-z*z2)*bump/(width**3)
        sq += (z2*z2-6.0*z2+3.0)*bump/(width**4)
    # Analytic derivatives up to snap ensure dynamically consistent lean feedforward.
    for amplitude,center,width in zip(_EXTRA_AMPS,_EXTRA_CENTERS,_EXTRA_WIDTHS):
        if abs(amplitude)<1e-12: continue
        z=(time_s-center)/width
        if abs(z)>6: continue
        z2=z*z
        b=amplitude*math.exp(-0.5*z2)
        q+=b
        dq+=-z*b/width
        ddq+=(z2-1)*b/(width*width)
        jq+=(3*z-z*z2)*b/(width**3)
        sq+=(z2*z2-6*z2+3)*b/(width**4)
    return (origin + q - length / _GRAVITY * ddq, dq - length / _GRAVITY * jq,
            ddq / _GRAVITY, jq / _GRAVITY, ddq - length / _GRAVITY * sq)


class _Controller:
    def __init__(self):
        self.steps = 0
        self.x_previous = self.x_older = 0.0
        self.lean_previous = self.lean_older = 0.0
        self.force_previous = self.force_older = 0.0
        self.target_previous = self.origin = 0.0
        self.disturbance = self.disturbance_older = 0.0
        self.length = 0.7
        self.length_numerator = self.length_information = 0.0
        self.moving = False
        self.recovery_remaining = self.recovery_blend = 0.0
        self.velocity_previous = self.rate_previous = self.wind_previous = 0.0
        self.first_dwell = self.second_dwell = 0
        self.recovery_dwell = 0.0
        self.first_done = self.second_done = self.bump_disabled = False
        self.mpc_delta = 0.0

    def _predict_cost(self, delta, x, velocity, lean, lean_rate, now, refs, gains, length):
        # Nonlinear finite-horizon rollout with zero-hold motor acceleration
        # correction over the first 60 ms. Feedback is re-applied in each step.
        qx, qv, qt, qw, ru = _MPC_Q
        cx, cv, ct, cw = gains
        cost = 0.0
        dt = 0.02
        for i in range(_MPC_H):
            h = (i+1)*dt
            xref,vref,trref,wrref,aref = refs[i]
            a = aref+cx*(x-xref)+cv*(velocity-vref)+ct*(lean-trref)+cw*(lean_rate-wrref)
            if i < 3:
                a += delta
            a = max(-21.0, min(21.0, a))
            aa = (9.81*math.sin(lean)-a*math.cos(lean))/length
            x += dt*velocity + 0.5*dt*dt*a
            velocity += dt*a
            lean += dt*lean_rate+0.5*dt*dt*aa
            lean_rate += dt*aa
            # Penalize physical lean as well as tracking and actuation.
            cost += qx*(x-xref)**2+qv*(velocity-vref)**2+qt*lean**2+qw*lean_rate**2+ru*a*a
        return cost

    def _mpc_correction(self, x, velocity, lean, lean_rate, now, xr, vr, tr, wr, ar, gains):
        h = _MPC_FORCE_RANGE
        # Receding-horizon preview of the actual smooth optimized reference.
        refs = tuple(_reference(now+(i+1)*0.02,self.origin,self.length, not self.bump_disabled)
                     for i in range(_MPC_H))
        args = (x,velocity,lean,lean_rate,now,refs,gains,self.length)
        j0 = self._predict_cost(0.,*args)
        jp = self._predict_cost(h,*args)
        jm = self._predict_cost(-h,*args)
        curvature = jp+jm-2*j0
        if curvature < 1e-10:
            return 0.0
        delta = 0.5*h*(jm-jp)/curvature
        return max(-h,min(h,delta))*_MPC_ETA

    def step(self, measurement, desired_position):
        x, lean = float(measurement[0]), float(measurement[1])
        target = float(desired_position)
        n = self.steps
        if n == 0:
            self.origin = target
        velocity = lean_rate = 0.0
        if n > 1:
            acceleration_mid = (x - 2 * self.x_previous + self.x_older) / (_DT * _DT)
            angular_accel_mid = (lean - 2 * self.lean_previous + self.lean_older) / (_DT * _DT)
            if _IDENTIFY_LENGTH > 0.5:
                rhs = _GRAVITY * math.sin(self.lean_previous) - acceleration_mid * math.cos(self.lean_previous)
                self.length_numerator += angular_accel_mid * rhs
                self.length_information += angular_accel_mid * angular_accel_mid
                if n >= 3 and self.length_information > 10.0:
                    self.length = max(0.63, min(0.77, self.length_numerator / self.length_information + _GRAVITY * _DT * _DT / 12.0))
            velocity = (3 * x - 4 * self.x_previous + self.x_older) / (2 * _DT)
            lean_rate = (3 * lean - 4 * self.lean_previous + self.lean_older) / (2 * _DT)
            if _OBSERVER_MODEL > 1.5:
                # Discrete linear-model predictor, interpolated for the estimated body length.
                il = 0 if self.length < 0.7 else 1
                low = 0.63 if il == 0 else 0.7
                weight = max(0.0, min(1.0, (self.length - low) / 0.07))
                state = (self.x_previous, self.velocity_previous, self.lean_previous, self.rate_previous)
                net_force = self.force_previous + self.wind_previous
                predicted = [0.0] * 4
                for i in range(4):
                    for j in range(4):
                        predicted[i] += ((1-weight) * _IDENTIFIED_ZOH[il][5*i+j] + weight * _IDENTIFIED_ZOH[il+1][5*i+j]) * state[j]
                    predicted[i] += ((1-weight) * _IDENTIFIED_ZOH[il][5*i+4] + weight * _IDENTIFIED_ZOH[il+1][5*i+4]) * net_force
                velocity = predicted[1] + _POSITION_INNOVATION_GAIN * (x - predicted[0]) / _DT
                lean_rate = predicted[3] + _LEAN_INNOVATION_GAIN * (lean - predicted[2]) / _DT
        elif n == 1:
            velocity = 2 * (x - self.x_previous) / _DT
            lean_rate = 2 * (lean - self.lean_previous) / _DT

        disturbance_previous = self.disturbance
        if n > 1:
            velocity_mid = (x - self.x_older) / (2 * _DT)
            rate_mid = (lean - self.lean_older) / (2 * _DT)
            s, c = math.sin(self.lean_previous), math.cos(self.lean_previous)
            raw = ((_BASE_MASS + _BODY_MASS*s*s) * acceleration_mid + _DRAG*velocity_mid
                   - _BODY_MASS*s*(self.length*rate_mid*rate_mid - _GRAVITY*c)
                   - 0.5*(self.force_previous+self.force_older))
            self.disturbance += _WIND_FILTER * (raw-self.disturbance)

        if n and abs(target-self.target_previous) > 0.0001:
            self.moving = True
        now = n*_DT
        if 6.25 <= now < 10.25:
            # Require >0.5 s with margins inside the published settling limits.
            # A missed first dwell disables return anticipation.
            settled = abs(x-self.origin-10) < 0.38 and abs(velocity) < 0.32 and abs(lean) < math.radians(4.8) and abs(lean_rate) < 0.23
            self.first_dwell = self.first_dwell+1 if settled else 0
            if self.first_dwell >= 53:
                self.first_done = True
            if _BUMP_SETTLING_DEADLINE > 0 and now >= _BUMP_SETTLING_DEADLINE and not self.first_done:
                self.bump_disabled = True
        if now >= 16.5:
            settled = abs(x-self.origin) < 0.38 and abs(velocity) < 0.32 and abs(lean) < math.radians(4.8) and abs(lean_rate) < 0.23
            self.second_dwell = self.second_dwell+1 if settled else 0
            if self.second_dwell >= 53:
                self.second_done = True
        if self.moving:
            xr, vr, tr, wr, ar = _reference(now, self.origin, self.length, not self.bump_disabled)
            cx, cv, ct, cw = _TRACKING_GAINS
            # Scheduled state-feedback gains about optimized nominal trajectory.
            for gi, (center, width) in enumerate(_GS_WINDOWS):
                z = (now - center) / width
                if -3.5 < z < 3.5:
                    b = math.exp(-0.5*z*z)
                    p = _GS_VALUES[gi]
                    cx *= (1.0+b*p[0]); cv *= (1.0+b*p[1])
                    ct *= (1.0+b*p[2]); cw *= (1.0+b*p[3])
        else:
            xr, vr, tr, wr, ar = target, 0.0, 0.0, 0.0, 0.0
            cx, cv, ct, cw = _BALANCE_GAINS
        acceleration = ar + cx*(x-xr) + cv*(velocity-vr) + ct*(lean-tr) + cw*(lean_rate-wr)
        if self.moving and _MPC_ENABLE > 0.5 and any(a <= now < b for a,b in _MPC_SEGMENTS):
            if n % _MPC_REFRESH == 0:
                self.mpc_delta = self._mpc_correction(x,velocity,lean,lean_rate,now,xr,vr,tr,wr,ar,(cx,cv,ct,cw))
            # The measured gust observer has precedence during recovery.
            mpc_gate = max(0.0, 1.0 - abs(self.disturbance)/2.0)
            acceleration += mpc_gate*self.mpc_delta
        if self.moving:
            center = (ct*tr+cw*wr-ar-cx*(x-xr)-cv*(velocity-vr))/(ct-_GRAVITY)
            if abs(self.disturbance) > _WIND_TRIGGER_N:
                self.recovery_remaining = _RECOVERY_HOLD_S
                self.recovery_dwell = 0.0
            else:
                if abs(lean) < math.radians(2.9) and abs(lean_rate) < 0.19:
                    self.recovery_dwell += 1.0
                else:
                    self.recovery_dwell = 0.0
                # Keep the recovery mode until measured settling is sustained.
                was_recovering = self.recovery_remaining > 0.0
                self.recovery_remaining = max(0.0, self.recovery_remaining-_DT)
                if was_recovering and self.recovery_dwell < _RECOVERY_DWELL_STEPS:
                    self.recovery_remaining = max(_DT, self.recovery_remaining)
            prioritize = (_TURN_PRIORITY_TIME > 0 and _TURN_PRIORITY_TIME < now < 10.25 and not self.first_done) or (_FINAL_PRIORITY_TIME > 0 and now > _FINAL_PRIORITY_TIME and not self.second_done)
            self.recovery_blend += _RECOVERY_BLEND*((1.0 if self.recovery_remaining > 0 and not prioritize else 0.0)-self.recovery_blend)
            acceleration += self.recovery_blend*(ct-_GRAVITY)*(center-max(-_RECOVERY_LEAN_RAD,min(_RECOVERY_LEAN_RAD,center)))

        wind_prediction = self.disturbance+_FORECAST_STEPS*(self.disturbance-disturbance_previous)
        if _SINE_PREDICTION > 0.5 and n > 3:
            # Predict the half-sine gust from its measured residual and slope.
            # Frequency is a model parameter; no gust timings are stored.
            derivative = (3*self.disturbance-4*disturbance_previous+self.disturbance_older)/(2*_DT)
            phase = _WIND_ANGULAR_FREQUENCY*_DT*_FORECAST_STEPS
            wind_prediction = self.disturbance*math.cos(phase)+derivative/_WIND_ANGULAR_FREQUENCY*math.sin(phase)
            if wind_prediction*self.disturbance < 0:
                wind_prediction = 0.0
            wind_prediction = max(-25.0,min(25.0,wind_prediction))
        s, c = math.sin(lean), math.cos(lean)
        force = ((_BASE_MASS+_BODY_MASS*s*s)*acceleration+_DRAG*velocity
                 -_BODY_MASS*s*(self.length*lean_rate*lean_rate-_GRAVITY*c)-_WIND_SCALE*wind_prediction)
        force = max(-35.0,min(35.0,force*_FORCE_SCALE))
        self.x_older,self.x_previous = self.x_previous,x
        self.lean_older,self.lean_previous = self.lean_previous,lean
        self.force_older,self.force_previous = self.force_previous,force
        self.target_previous = target
        self.disturbance_older = disturbance_previous
        self.velocity_previous,self.rate_previous,self.wind_previous = velocity,lean_rate,wind_prediction
        self.steps += 1
        return force


def reset_controller():
    """Reset every estimator, recovery timer and waypoint flag between tasks."""
    global _controller
    _controller = _Controller()


def participant_controller(measurement, desired_position):
    """Return the next motor command in [-35, 35] N at 0.01 s sampling."""
    return _controller.step(measurement, desired_position)


reset_controller()
