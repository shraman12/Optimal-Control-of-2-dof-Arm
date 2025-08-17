#!/usr/bin/env python
# coding: utf-8

# In[3]:


#TASK 0

import numpy as np
from scipy.integrate import solve_ivp

class FlexibleRoboticArm:
    def __init__(self, params):
        # System parameters
        self.m1 = params['m1']
        self.m2 = params['m2']
        self.l1 = params['l1']
        self.l2 = params['l2']
        self.r1 = params['r1']
        self.r2 = params['r2']
        self.I1 = params['I1']
        self.I2 = params['I2']
        self.g = params['g']
        self.f1 = params['f1']
        self.f2 = params['f2']
        self.dt = 0.01  # Discretization time step

    def M_matrix(self, theta2):
        """Compute mass matrix M(θ1, θ2)"""
        M11 = self.I1 + self.I2 + self.m1*self.r1*2 + self.m2*(self.l1**2 + self.r2**2) + \
              2*self.m2*self.l1*self.r2*np.cos(theta2)
        M12 = self.I2 + self.m2*self.r2**2 + self.m2*self.l1*self.r2*np.cos(theta2)
        M21 = M12
        M22 = self.I2 + self.m2*self.r2**2
        return np.array([[M11, M12], [M21, M22]])

    def C_matrix(self, theta2, theta1_dot, theta2_dot):
        """Compute Coriolis matrix C(θ1, θ2, θ̇1, θ̇2)"""
        C11 = -self.m2*self.l1*self.r2*np.sin(theta2)*theta2_dot*(theta2_dot+2*theta1_dot)
        C21 = self.m2*self.l1*self.r2*np.sin(theta2)*theta1_dot**2
        return np.array([C11, C21])

    def G_vector(self, theta1, theta2):
        """Compute gravity vector G(θ1, θ2)"""
        G1 = self.g*(self.m1*self.r1 + self.m2*self.l1)*np.sin(theta1) + \
             self.g*self.m2*self.r2*np.sin(theta1 + theta2)
        G2 = self.g*self.m2*self.r2*np.sin(theta1 + theta2)
        return np.array([G1, G2])

    def F_matrix(self):
        """Compute friction matrix F"""
        return np.array([[self.f1, 0], [0, self.f2]])


    def continuous_dynamics(self, t, state, u):
        """Continuous-time dynamics"""
        theta1, theta2, theta1_dot, theta2_dot = state

        if theta1<0:
            theta1=-theta1%(2*np.pi)
        if theta1>0:
            theta1=theta1%(2*np.pi)
        if theta2<0:
            theta2=-theta2%(2*np.pi)
        if theta2>0:
            theta2=theta2%(2*np.pi)


        # Compute matrices
        M = self.M_matrix(theta2)
        C = self.C_matrix(theta2, theta1_dot, theta2_dot)
        G = self.G_vector(theta1, theta2)
        F = self.F_matrix()

        
        # Compute acceleration
        theta_dot = np.array([theta1_dot, theta2_dot])
        theta_ddot = np.linalg.solve(
            M, 
            np.array([u, 0]) - C - G - F @ theta_dot
        )
        
        return np.array([theta1_dot, theta2_dot, theta_ddot[0], theta_ddot[1]])

    def discrete_dynamics(self, state, u):
        """Discrete-time dynamics using RK45 integration"""
        if len(state.shape) > 1:  # Ensure state is 1-dimensional
            state = state.flatten()
        sol = solve_ivp(
            fun=lambda t, y: self.continuous_dynamics(t, y, u),
            t_span=(0, self.dt),
            y0=state,
            method='RK45'
        )
        
        #print("state:",state)
        next_state= sol.y[:, -1]
        if next_state[0]<0:
            next_state[0]=-next_state[0]%(2*np.pi)
        if next_state[0]>0:
            next_state[0]=next_state[0]%(2*np.pi)
        if next_state[1]<0:
            next_state[1]=-next_state[1]%(2*np.pi)
        if next_state[1]>0:
            next_state[1]=next_state[1]%(2*np.pi)
            
        return next_state
    


    def get_state_space_matrices(self, state, u):
        """Compute linearized discrete-time state-space matrices A and B"""
        # Numerical computation of A and B matrices using finite differences
        eps = 1e-5
        A = np.zeros((4, 4))
        B = np.zeros((4, 1))
        
        # Compute A matrix
        for i in range(4):
            state_plus = state.copy()
            state_plus[i] += eps
            state_next_plus = self.discrete_dynamics(state_plus, u)
            
            state_minus = state.copy()
            state_minus[i] -= eps
            state_next_minus = self.discrete_dynamics(state_minus, u)
            #print("x:", state)
            #print("A numerator:",state_next_plus - state_next_minus)
            
            A[:, i] = (state_next_plus - state_next_minus) / (2*eps)
        
        # Compute B matrix
        u_plus = u + eps
        state_next_plus = self.discrete_dynamics(state, u_plus)
        u_minus = u - eps
        state_next_minus = self.discrete_dynamics(state, u_minus)
        #print("B numerator:",(state_next_plus - state_next_minus).reshape(-1,1))
        B = (state_next_plus - state_next_minus).reshape(-1, 1) / (2*eps)
        
        return A, B

# Example usage
params = {
    'm1': 1.0, 'm2': 1.0,
    'l1': 1.0, 'l2': 1.0,
    'r1': 0.5, 'r2': 0.5,
    'I1': 0.33, 'I2': 0.33,
    'g': 9.81, 'f1': 0.1, 'f2': 0.1
}

robot = FlexibleRoboticArm(params)

# Test discrete dynamics
state = np.array([0.0, 0.0, 0.0, 0.0])  
u = 0.0  # Input torque
next_state = robot.discrete_dynamics(state, u)


A, B = robot.get_state_space_matrices(state, u)


# In[4]:


pip install control


# In[5]:


#TASK 1

import control
from scipy.optimize import fsolve
from scipy.interpolate import interp1d
from scipy.linalg import solve_continuous_are
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt


def find_equilibria(robot):
    """Find equilibrium points of the robot"""
    
    def equilibrium_equations(x):
        theta1, theta2 = x
        # At equilibrium, all velocities and accelerations are zero
        # Only gravity terms remain
        G = robot.G_vector(theta1, theta2)
        return G  # Should be [0, 0] at equilibrium
    
    eq1 = fsolve(equilibrium_equations, [0, 0])
    eq2 = fsolve(equilibrium_equations, [np.pi, np.pi])
    
    return eq1, eq2

class OptimalControl:
    def __init__(self, robot, eq1, eq2, T):
        self.robot = robot
        self.eq1 = eq1
        self.eq2 = eq2
        self.T = T
        self.dt = robot.dt

    def cost_function(self, X, U, Q, R):
        """
        Compute the cost function J = sum(x.T*Q*x + u.T*R*u)
        """
        cost = 0
        for t in range(self.T - 1):
            x = X[:, t]
            u = np.array([U[t]]) 
            cost += x.T @ Q @ x + u.T @ R @ u
        cost += X[:, -1].T @ Q @ X[:, -1]

        return cost

    def newton_step(self, X, U, Q, R):
        grad_X = np.zeros_like(X)
        grad_U = np.zeros_like(U)
        hess_X = np.zeros((4, 4, self.T))
        for t in range(self.T):
            x = X[:, t]
            u = U[t] if t < self.T - 1 else 0
            A, B = self.robot.get_state_space_matrices(x, u)
            # Gradients
            grad_X[:, t] += 2 * Q @ x
            if t < self.T - 1:
                grad_U[t] += 2 * R[0, 0] * u

            # Hessians
            hess_X[:, :, t] = 2 * Q
            hess_U = 2 * R[0, 0]  # Diagonal entry

            # Propagate gradients
            if t < self.T - 2:
                grad_X[:, t + 1] += A.T @ grad_X[:, t]
                if t < self.T - 1:
                    grad_U[t] += B.T @ grad_X[:, t + 1]

        return grad_X, grad_U, hess_X, hess_U
    


    def optimize(self, Q, R, max_iters=10, tol=1e-6):
        """
        Optimize the trajectory and control using Newton's-like algorithm.
        """
        # Initial guess: linear interpolation for states, zeros for control
        X = np.zeros((4, self.T))
        U = np.zeros(self.T)

        t_vals = np.linspace(0, T * self.robot.dt, self.T)
        X[0, :] = np.linspace(self.eq1[0], self.eq2[0], self.T)  # Linear interpolation for theta1
        X[1, :] = np.linspace(self.eq1[1], self.eq2[1], self.T)  # Linear interpolation for theta2
        
        costs = []  # Track costs
        descent_norms = []  # Track norm of descent directions


        delta_U = np.zeros_like(U)
        for iteration in range(max_iters):
            # Update U based on the state-space dynamics
            
            for t in range(self.T - 1):
                A, B = self.robot.get_state_space_matrices(X[:,t], U[t])
                U[t] = (np.linalg.pinv(B) @ (X[:, t + 1] - A @ X[:, t])).item()

            grad_X, grad_U, hess_X, hess_U = self.newton_step(X, U, Q, R)
            
            cost = self.cost_function(X, U, Q, R)
            costs.append(cost)

            for t in range(self.T):
                delta_U[t] = -grad_U[t]/hess_U
                
            descent_norm = np.linalg.norm(grad_U)
            descent_norms.append(descent_norm)

            U += delta_U
            U=np.clip(U,-100,100)
            Xm = grad_X * self.dt
            for t in range(self.T):
                if Xm[0,t]<0:
                    Xm[0,t]=-Xm[0,t]%(2*np.pi)
                if Xm[0,t]>0:
                    Xm[0,t]=Xm[0,t]%(2*np.pi)
                if Xm[1,t]<0:
                    Xm[1,t]=-Xm[1,t]%(2*np.pi)
                if Xm[1,t]>0:
                    Xm[1,t]=Xm[1,t]%(2*np.pi)
            X -= Xm
            
            for t in range(self.T - 1):
                X[:, t + 1] = self.robot.discrete_dynamics(X[:, t], U[t])

            # Check for convergence
            if np.linalg.norm(grad_X) + np.linalg.norm(grad_U) < tol:
                print(f"Converged in {iteration} iterations.")
                break
                
         # Plot Descent Norms
        plt.figure(figsize=(12, 4))
        plt.semilogy(descent_norms, label="Norm of Descent Direction")
        plt.xlabel("Iteration")
        plt.ylabel("Descent Norm (log scale)")
        plt.title("Norm of Descent Directions")
        plt.grid()
        plt.legend()
        plt.show()

        # Plot Costs
        plt.figure(figsize=(12, 4))
        plt.semilogy(costs, label="Cost")
        plt.xlabel("Iteration")
        plt.ylabel("Cost (log scale)")
        plt.title("Cost Along Iterations")
        plt.grid()
        plt.legend()
        plt.show()
        

        return X, U



eq1, eq2 = find_equilibria(robot)
print("Equilibrium 1:",eq1)
print("Equilibrium 2:",eq2)

# Define trajectory duration
T = 10

# Initialize optimal control solver
oc = OptimalControl(robot, eq1, eq2, T)

# Define cost weights
Q = np.diag([0.1, 0.1, 0.01, 0.01])  # State cost
R = np.array([[0.1]])          # Control cost


X_opt= np.zeros((4, 3*T))
U_opt = np.zeros(3*T - 1)
X_opt[0,:T] = eq1[0]
X_opt[1,:T] = eq1[1]
X_opt[0,2*T:] = eq2[0]
X_opt[1,2*T:] = eq2[1]

X_opt[:,T:2*T], U_opt[T:2*T] = oc.optimize(Q, R)

# Plot optimal trajectory
plt.figure(figsize=(12, 8))

plt.subplot(3, 1, 1)
plt.plot(np.linspace(0, T * robot.dt, 3*T), X_opt[0, :], label='θ1',color="red")
plt.plot(np.linspace(0, T * robot.dt, 3*T), X_opt[1, :], label='θ2', color="green", linestyle='--')
plt.legend()
plt.grid()
plt.title("Optimal State Trajectory")
plt.ylabel("Joint Angles (rad)")

plt.subplot(3, 1, 2)
plt.plot(np.linspace(0, T * robot.dt, 3*T), X_opt[2, :], label='θ̇1')
plt.plot(np.linspace(0, T * robot.dt, 3*T), X_opt[3, :], label='θ̇2', linestyle='--')
plt.legend()
plt.grid()
plt.ylabel("Joint Velocities (rad/s)")

plt.subplot(3, 1, 3)
plt.plot(np.linspace(0, T * robot.dt, 3*T - 1), U_opt, label='Control Input')
plt.legend()
plt.grid()
plt.ylabel("Torque (N·m)")
plt.xlabel("Time (s)")

plt.tight_layout()
plt.show()


# In[6]:


#TASK 2

class OptimalControlTask2:
    def __init__(self, robot, eq1, eq2, T):
        self.robot = robot
        self.eq1 = eq1
        self.eq2 = eq2
        self.T = T
        self.dt = robot.dt

    def generate_quasi_static_trajectory(self):
        """
        Generate a quasi-static trajectory as a collection of equilibrium points between eq1 and eq2.
        """
        theta1_vals = np.linspace(self.eq1[0], self.eq2[0], self.T)
        theta2_vals = np.linspace(self.eq1[1], self.eq2[1], self.T)

        trajectory = np.zeros((4, self.T))
        for i in range(self.T):
            # At equilibrium, angular velocities are zero
            trajectory[:, i] = [theta1_vals[i], theta2_vals[i], 0, 0]

        return trajectory

    def lqr_gain(self, A, B, Q, R):
        """
        Compute LQR feedback gain matrix K using the control library.
        """
        try:
            K, _, _ = control.lqr(A, B, Q, R)
        except Exception as e:
            print(f"LQR computation failed: {e}")
            K = np.zeros((R.shape[0], A.shape[0]))  # Fallback to zero gain
            
        return K

    def trajectory_tracking(self, X_ref, Q, R):
        """
        Perform trajectory tracking using LQR feedback.
        """
        X = np.zeros_like(X_ref)
        U = np.zeros(self.T-1)
        U[:] = np.random.uniform(-1, 1, size=U.shape)

        # Initialize state at the first point of the reference trajectory
        X[:, 0] = X_ref[:, 0]

        for t in range(self.T - 1):
            # Linearize system around the current reference state
            A, B = self.robot.get_state_space_matrices(X[:, t], U[t])

            # Compute LQR gain
            K = self.lqr_gain(A, B, Q, R)

            # Control law: u = -K(x - x_ref)
            U[t] = np.clip((-K @ (X[:, t] - X_ref[:, t])).item(),-1000, 1000)

            # Update state using discrete dynamics
            X[:, t + 1] = self.robot.discrete_dynamics(X[:, t], U[t])
            
            if X[0,t+1]<0:
                X[0,t+1]=-X[0,t+1]%(2*np.pi)
            if X[0,t+1]>0:
                 X[0,t+1]=X[0,t+1]%(2*np.pi)
            if X[1,t+1]<0:
                X[1,t+1]=-X[1,t+1]%(2*np.pi)
            if X[1,t+1]>0:
                 X[1,t+1]=X[1,t+1]%(2*np.pi)

        return X, U

    def refine_trajectory(self, X, U, Q, R, max_iters=10, tol=1e-3):
        """
        Refine the trajectory using a Newton's-like optimization approach.
        """
        
        costs = []  # Track costs
        descent_norms = []  # Track norm of descent directions

        for iteration in range(max_iters):
            # Compute gradients (can be extended if needed)
            grad_X = np.zeros_like(X)
            grad_U = np.zeros_like(U)

            # Compute gradients backward in time
            for t in reversed(range(self.T - 1)):
                # Compute cost gradients for state and control
                grad_X[:, t] += 2 * Q @ (X[:, t] - X_ref[:, t])
                grad_U[t] += 2 * R[0,0] * U[t]
                
                # Propagate gradient to the next time step using A and B
                if t < self.T - 2:
                    A, B = self.robot.get_state_space_matrices(X[:, t], U[t])
                    grad_X[:, t] += A.T @ grad_X[:, t + 1]
                    grad_U[t] += (B.T @ grad_X[:, t + 1]).item()
                    
            descent_norm = np.linalg.norm(grad_X) + np.linalg.norm(grad_U)
            descent_norms.append(descent_norm)


            # Gradient descent update (example implementation, customize as needed)
            Xm = grad_X * self.dt
            
            for t in range(self.T):
                if Xm[0,t]<0:
                    Xm[0,t]=-Xm[0,t]%(2*np.pi)
                if Xm[0,t]>0:
                    Xm[0,t]=Xm[0,t]%(2*np.pi)
                if Xm[1,t]<0:
                    Xm[1,t]=-Xm[1,t]%(2*np.pi)
                if Xm[1,t]>0:
                    Xm[1,t]=Xm[1,t]%(2*np.pi)
                
            X = X-Xm
            

            U -= grad_U*self.dt
            
            # Compute and store cost
            cost = (
            np.sum(np.einsum("ij,ji->i", X.T, Q @ X))  # Cost from states
            + np.sum(U * R[0, 0] * U))  # Cost from inputs
            
            costs.append(cost)


            
            # Check for convergence
            if np.linalg.norm(grad_X) + np.linalg.norm(grad_U) < tol:
                print(f"Converged in {iteration} iterations.")
                break
                
         # Plot Descent Norms
        plt.figure(figsize=(12, 4))
        plt.semilogy(descent_norms, label="Norm of Descent Direction")
        plt.xlabel("Iteration")
        plt.ylabel("Descent Norm (log scale)")
        plt.title("Norm of Descent Directions")
        plt.grid()
        plt.legend()
        plt.show()

        # Plot Costs
        plt.figure(figsize=(12, 4))
        plt.semilogy(costs, label="Cost")
        plt.xlabel("Iteration")
        plt.ylabel("Cost (log scale)")
        plt.title("Cost Along Iterations")
        plt.grid()
        plt.legend()
        plt.show()

        return X, U


eq1, eq2 = find_equilibria(robot)

print("Equilibrium 2:", eq2)
print("Equilibrium 1:", eq1)

T = 100

oc = OptimalControlTask2(robot, eq1, eq2, T)

# Define cost weights
Q = np.diag([1, 1, 0.1, 0.1])  # State cost
R = np.array([[0.01]])          # Control cost

if not np.all(np.linalg.eigvals(Q) > 0):
    raise ValueError("Matrix Q is not positive definite.")
if R <= 0:
    raise ValueError("Matrix R must be positive.")

# Step 1: Generate quasi-static trajectory
X_ref = oc.generate_quasi_static_trajectory()

# Step 2: Perform trajectory tracking using LQR
X_tracked, U_tracked = oc.trajectory_tracking(X_ref, Q, R)

# Step 3: Refine the trajectory using Newton's-like algorithm
X_opt, U_opt = oc.refine_trajectory(X_tracked, U_tracked, Q, R)

print("theta1final:", X_opt[0,T-1])
print("theta2final:", X_opt[1,T-1])

# Plot results
plt.figure(figsize=(12, 8))

plt.subplot(4, 1, 1)
plt.plot(np.linspace(0, T * robot.dt, T), X_opt[0, :], label='θ1')
plt.plot(np.linspace(0, T * robot.dt, T), X_ref[0, :], label='Reference θ1', linestyle='--')
plt.legend()
plt.grid()
plt.title("Optimal State Trajectory")
plt.ylabel("Joint Angles (rad)")

plt.subplot(4, 1, 2)
plt.plot(np.linspace(0, T * robot.dt, T), X_opt[1, :], label='θ2')
plt.plot(np.linspace(0, T * robot.dt, T), X_ref[1, :], label='Reference θ2', linestyle='--')
plt.legend()

plt.subplot(4, 1, 3)
plt.plot(np.linspace(0, T * robot.dt, T), X_opt[2, :], label='θ̇1')
plt.plot(np.linspace(0, T * robot.dt, T), X_opt[3, :], label='θ̇2')
plt.legend()
plt.grid()
plt.ylabel("Joint Velocities (rad/s)")

plt.subplot(4, 1, 4)
plt.plot(np.linspace(0, T * robot.dt, T - 1), U_opt, label='Control Input')
plt.legend()
plt.grid()
plt.ylabel("Torque (N·m)")
plt.xlabel("Time (s)")

plt.tight_layout()
plt.show()


# In[7]:


#TASK 3

def solve_lqr(A, B, Q, R, Q_f, T):
    """
    Solve the discrete-time LQR problem using backward Riccati recursion.
    """
    P = [None] * T  # Store P_t matrices
    K = [None] * (T - 1)  # Store K_t feedback gains

    # Terminal cost
    P[-1] = Q_f

    # Backward Riccati recursion
    for t in reversed(range(T - 1)):
        P_next = P[t + 1]
        K[t] = np.linalg.inv(R + B.T @ P_next @ B) @ (B.T @ P_next @ A)
        P[t] = Q + A.T @ P_next @ A - A.T @ P_next @ B @ K[t]

    return K

def compute_lqr_trajectory(robot, X_ref, Q, R, Q_f, T):
    """
    Compute the trajectory using LQR-based control for the given reference trajectory.
    """
    # Initialize state and control trajectories
    X = np.zeros_like(X_ref)  # State trajectory
    U = np.zeros(T - 1)       # Control inputs

    # Set initial state to match the reference
    X[:, 0] = X_ref[:, 0]

    # Linearize the system at each time step
    A, B = robot.get_state_space_matrices(X_ref[:, 0], U[0])

    K = solve_lqr(A, B, Q, R, Q_f, T)

    # Forward simulate the trajectory using LQR control
    for t in range(T-1):
    
        U[t] = (-K[t] @ (X[:, t] - X_ref[:, t])).item()

        X[:, t + 1] = robot.discrete_dynamics(X[:, t], U[t])
        
    

    return X, U

# Define cost matrices
Q_task3 = np.diag([10, 10, 1, 1])  # State cost
R_task3 = np.array([[1]])          # Control cost
Q_f_task3 = Q_task3                # Terminal state cost

# Perform LQR control for Task 3
X_lqr, U_lqr = compute_lqr_trajectory(robot, X_opt, Q_task3, R_task3, Q_f_task3, T)

print("theta1_ref_final:",X_opt[0,T-1])
print("theta1_final:",X_lqr[0,T-1])
print("theta2_ref_final:",X_opt[1,T-1])
print("theta2_final:",X_lqr[1,T-1])

# Plot LQR-controlled trajectory and control inputs
plt.figure(figsize=(12, 8))

plt.subplot(4, 1, 1)
plt.plot(np.linspace(0, T * robot.dt, T), X_lqr[0, :], label='θ1 (LQR)')
plt.plot(np.linspace(0, T * robot.dt, T), X_opt[0, :], label='θ1 (Reference)', linestyle='--')
plt.legend()
plt.grid()
plt.title("LQR-Controlled Trajectory")
plt.ylabel("Joint Angles (rad)")

plt.subplot(4, 1, 2)
plt.plot(np.linspace(0, T * robot.dt, T), X_lqr[1, :], label='θ2 (LQR)')
plt.plot(np.linspace(0, T * robot.dt, T), X_opt[1, :], label='θ2 (Reference)', linestyle='--')
plt.legend()
plt.grid()
plt.title("LQR-Controlled Trajectory")
plt.ylabel("Joint Angles (rad)")

plt.subplot(4, 1, 3)
plt.plot(np.linspace(0, T * robot.dt, T), X_lqr[2, :], label='θ̇1 (LQR)')
plt.plot(np.linspace(0, T * robot.dt, T), X_lqr[3, :], label='θ̇2 (LQR)')
plt.legend()
plt.grid()
plt.ylabel("Joint Velocities (rad/s)")

plt.subplot(4, 1, 4)
plt.plot(np.linspace(0, T * robot.dt, T - 1), U_lqr, label='Control Input (LQR)')
plt.legend()
plt.grid()
plt.ylabel("Torque (N·m)")
plt.xlabel("Time (s)")

plt.tight_layout()
plt.show()

# Define perturbed initial conditions
initial_conditions = [
    X_opt[:, 0],
    X_opt[:, 0] + np.array([0.5, 0, 0, 0]),  # Perturb θ1
    X_opt[:, 0] + np.array([0, 0.8, 0, 0]),  # Perturb θ2
    X_opt[:, 0] + np.array([0.5, 0.8, 0, 0]),  # Perturb both θ1 and θ2
]

tracking_errors = []

plt.figure(figsize=(12, 8))

for idx, x0_perturbed in enumerate(initial_conditions):
    # Compute LQR trajectory with perturbed initial condition
    X_lqr_perturbed, U_lqr_perturbed = compute_lqr_trajectory(robot, X_opt, Q_task3, R_task3, Q_f_task3, T)

    # Compute tracking error
    tracking_error = np.linalg.norm(X_lqr_perturbed - X_opt, axis=0)
    tracking_errors.append(tracking_error)

    # Plot tracking error
    plt.plot(
        np.linspace(0, T * robot.dt, T),
        tracking_error,
        label=f"Tracking Error (Perturbation {idx + 1})"
    )

plt.xlabel("Time (s)")
plt.ylabel("Tracking Error (Norm)")
plt.title("LQR Tracking Error for Different Initial Conditions")
plt.legend()
plt.grid()
plt.show()


# In[8]:


get_ipython().system('pip install cvxpy')


# In[11]:


#TASK 4

import cvxpy as cp

def mpc_solver(A, B, Q, R, Q_f, x_gen, u_gen, x0_perturbed, T_pred, T_total, u_max, u_min):
    """
    MPC solver to track the reference trajectory (x_gen, u_gen).
    """
    x_mpc = np.zeros((A.shape[0], T_total))  # State trajectory
    u_mpc = np.zeros(T_total - 1)  # Control trajectory

    x_mpc[:, 0] = x0_perturbed.flatten()

    for t in range(T_total - 1):
        # Define optimization variables for the prediction horizon
        x = cp.Variable((A.shape[0], T_pred))
        u = cp.Variable( T_pred - 1)
        cost = 0
        constraints = []

        for k in range(min(T_pred - 1, T_total - t - 1)):

            x_diff = x[:, k] - x_gen[:, t + k].reshape(-1)
            u_diff = u[k] - u_gen[t + k].reshape(-1)
            cost += cp.quad_form(x_diff, Q) + cp.quad_form(u_diff, R)

            constraints += [
                x[:, k + 1] == A @ x[:, k] + B @ u[k,np.newaxis],
                u_min <= u[ k],
                u[k] <= u_max,
            ]
            
        terminal_index = min(t + T_pred - 1, T_total - 1)
        cost += cp.quad_form(x[:, T_pred - 1] - x_gen[:, terminal_index].reshape(-1), Q_f)

        # Initial state constraint
        constraints += [x[:, 0] == x_mpc[:, t]]

        problem = cp.Problem(cp.Minimize(cost), constraints)
        problem.solve()

        if problem.status != cp.OPTIMAL:
            raise ValueError(f"MPC optimization failed at time step {t}")

        u_mpc[t] = u[0].value
        x_mpc[:, t + 1] = (A @ x_mpc[:, t] + B @ u_mpc[t,np.newaxis]).flatten()

    return x_mpc, u_mpc



T_pred = 10  # Prediction horizon
T_total = X_opt.shape[1]  # Total simulation time
x_gen=X_opt
x0_perturbed = x_gen[:, 0] + np.array([1, 1, 1, 1])  # Perturb the initial condition
u_max = 1000  
u_min = -1000

Q_task4 = np.diag([10, 10, 1, 1])
R_task4 = np.array([[1]])
Q_f_task4 = Q_task4

x_mpc, u_mpc = mpc_solver(A, B, Q_task4, R_task4, Q_f_task4, x_gen, U_opt, x0_perturbed, T_pred, T_total, u_max, u_min)

# Plot the results
plt.figure(figsize=(12, 8))

plt.subplot(3, 1, 1)
plt.plot(np.linspace(0, T_total * robot.dt, T_total), x_mpc[0, :], label='θ1 (MPC)')
plt.plot(np.linspace(0, T_total * robot.dt, T_total), x_gen[0, :], label='θ1 (Reference)', linestyle='--')
plt.legend()
plt.grid()
plt.ylabel("θ1 (rad)")

plt.subplot(3, 1, 2)
plt.plot(np.linspace(0, T_total * robot.dt, T_total), x_mpc[1, :], label='θ2 (MPC)')
plt.plot(np.linspace(0, T_total * robot.dt, T_total), x_gen[1, :], label='θ2 (Reference)', linestyle='--')
plt.legend()
plt.grid()
plt.ylabel("θ2 (rad)")

plt.subplot(3, 1, 3)
plt.plot(np.linspace(0, T_total * robot.dt, T_total - 1), u_mpc, label='Control Input (MPC)')
plt.legend()
plt.grid()
plt.ylabel("Torque (N·m)")
plt.xlabel("Time (s)")

plt.tight_layout()
plt.show()

# Define perturbed initial conditions
initial_conditions_mpc = [
    x_gen[:, 0],  
    x_gen[:, 0] + np.array([0.5, 0, 0, 0]), 
    x_gen[:, 0] + np.array([0, 0.5, 0, 0]),  
    x_gen[:, 0] + np.array([0.5, 0.5, 0, 0]),  
]

tracking_errors_mpc = []

plt.figure(figsize=(12, 8))

for idx, x0_perturbed_mpc in enumerate(initial_conditions_mpc):

    x_mpc_perturbed, u_mpc_perturbed = mpc_solver(
        A, B, Q_task4, R_task4, Q_f_task4, x_gen, U_opt, x0_perturbed_mpc, T_pred, T_total, u_max, u_min
    )

    tracking_error_mpc = np.linalg.norm(x_mpc_perturbed - x_gen, axis=0)
    tracking_errors_mpc.append(tracking_error_mpc)

    # Plot tracking error
    plt.plot(
        np.linspace(0, T_total * robot.dt, T_total),
        tracking_error_mpc,
        label=f"Tracking Error (Perturbation {idx + 1})"
    )

plt.xlabel("Time (s)")
plt.ylabel("Tracking Error (Norm)")
plt.title("MPC Tracking Error for Different Initial Conditions")
plt.legend()
plt.grid()
plt.show()


# In[12]:


#TASK 5

from matplotlib.animation import FuncAnimation
import numpy as np
import matplotlib.pyplot as plt
get_ipython().run_line_magic('matplotlib', 'notebook')


def animate_robot_lqr(X_lqr, X_opt, dt):
    """
    Animates the robot dynamics for Task 3 using LQR-controlled trajectory.
    """
    T = X_lqr.shape[1]

    fig, ax = plt.subplots()
    ax.set_xlim(-2, 2)  
    ax.set_ylim(-2, 2)

    robot_line, = ax.plot([], [], 'o-', lw=3, color="blue", label="LQR-Controlled Path")
    reference_line, = ax.plot([], [], 'o--', lw=2, color="green", label="Reference Path")
    time_text = ax.text(0.05, 0.9, '', transform=ax.transAxes)

    ax.legend()
    ax.set_title("Flexible Robotic Arm - LQR-Controlled Animation")
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")

    # Initial setup function for the animation
    def init():
        robot_line.set_data([], [])
        reference_line.set_data([], [])
        time_text.set_text('')
        return robot_line, reference_line, time_text

    # Update function for each frame of the animation
    def update(frame):

        theta1_lqr = X_lqr[0, frame]
        theta2_lqr = X_lqr[1, frame]
        
        x_lqr = [0, np.sin(theta1_lqr), np.sin(theta1_lqr)+np.sin(theta2_lqr)]
        y_lqr = [0, -np.cos(theta1_lqr), -np.cos(theta1_lqr)-np.cos(theta2_lqr)]

        theta1_opt = X_opt[0, frame]
        theta2_opt = X_opt[1, frame]

        # Compute robot end-effector position (Reference)
        x_opt = [0, -np.sin(theta1_opt), -np.sin(theta1_opt)-np.sin(theta2_opt)]
        y_opt = [0, -np.cos(theta1_opt), -np.cos(theta1_opt)-np.cos(theta2_opt)]

        robot_line.set_data(x_lqr, y_lqr)
        reference_line.set_data(x_opt, y_opt)

        # Update time text
        time_text.set_text(f'time = {frame * dt:.2f}s')

        return robot_line, reference_line, time_text

    # Create the animation
    ani = FuncAnimation(fig, update, frames=T, init_func=init, blit=True, interval=dt * 1000)
    plt.show()

if __name__ == "__main__":
    animate_robot_lqr(X_lqr, X_opt, robot.dt)


# In[ ]:




