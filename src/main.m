%% Introduction

% Tareq El Kajjyouy | Politecnico di Milano
% 29/11/2026
clear all
clc

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 1) DEFINE THE FEEDFORWARD SYSTEM %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%% Plot settings
set(groot, ...
    'defaultTextInterpreter', 'latex', ...
    'defaultAxesTickLabelInterpreter', 'latex', ...
    'defaultLegendInterpreter', 'latex', ...
    'defaultAxesFontSize', 14, ...
    'defaultLineLineWidth', 2, ...
    'defaultAxesTitleFontSizeMultiplier', 20/14, ...
    'defaultAxesTitleFontWeight', 'bold');

%% Define the parameters
% System's data
r = 1;  % [m]
l = 5; % [m]
m = 250; % [kg]
cv = 60; % [N*s / m]
ctheta = 40; % [N*m*s / rad]
J_inertia = 150; % [kg * m^2]
g = 9.81; % [m/s^2]
sigma = 0.2;
alpha = 1/(sigma*sqrt(2*pi));

% Initial and final conditions
% z = state = [x, y, v, phi, theta, omega]
z0 = [0; 0; 1; pi/4; 0; 0.1];        
zf = [10; 10; 1; pi/4; pi/4; 1];
xc = (z0(1) + zf(1)) / 2;
yc = (z0(2) + zf(2)) / 2;


% Weights and penalty coefficient
W = diag([1/100^2, 1/40^2])*0.01; % HP: maximum thrust 
P = diag([
    1; % x
    1; % y
    10;                % v 
    1;                 % phi
    1;                 % theta
    1                  % omega
    ]);


% Variables for loop and LBFGS algorithm
max_iter = 300; % maximum number of iterations
step1 = 1e-3; % speed of control adjustment (gradient descent method) (i.e. our tau)
step2 = 0.3; % speed of control adjustment (LBFGS algorithm)
eps = 1e-2; % exit tolerance condition
mem = 5; % mem-step memorized (LBFGS algorithm) 

% Initialize variables for LBFGS algorithm
S_u=[];
Y_u=[];
g_old=0;
u_old=0;

%% Define the variables
% States of the system
syms x y theta phi omega v real
z = [x; y; v; phi; theta; omega];

% Input of the system - T and tau are defined by the problem as such
syms u1 u2 real
u = [u1; u2];
T = u1 + u2;
tau = u2 - u1;

% Define the Lagrange multipliers
syms lmb1 lmb2 lmb3 lmb4 lmb5 lmb6 real
lmb = [lmb1; lmb2; lmb3; lmb4; lmb5; lmb6];

% Define the parameters (IT MIGHT BECOME USEFUL)
% syms m w1 w2 alpha xc yc r sigma real
% syms x_f y_f real
% syms P11 P22 P33 P44 P55 P66 real


%% Define the dynamics and cost functional
% State equations dot_z = f(z, u)
f = [v * cos(phi); 
     v * sin(phi);
     (T*cos(theta - phi)- cv * v)/m;
     (T*sin(theta - phi))/(m*v);
     omega;
     (l*tau - ctheta*omega)/J_inertia]; % there's no "@", so it is not seen as a function.

% Gaussian constraint of the system 
penalty = alpha * exp((r^2 - (x - xc)^2 - (y - yc)^2) / sigma);

% Cost deriving from the motor
lagrangian = 1/2 * (W(1, 1) * u1^2 + W(2, 2) * u2^2) + penalty;

% Mayer value (i.e. terminal cost, penalty for the end) => distance of =!
% Take care of dimensioning problem ("apple and orange")
% It has to be positive definite
% pvalue = 60;
% P = diag([pvalue, pvalue, pvalue, 2*pi, 2*pi, pvalue]);  
% mayer = 1/2 * (z - zf)' * P * (z - zf); % WE NEED TO HIGHLIGHT THAT IT IS z (at final time instant)

%% Development of Hamiltonian and determination of optimality condition
% The Hamiltonian is needed in order to find the optimum
hamiltonian = lagrangian + lmb' * f; % H(z, u, lambda) = L(z, u) + lambda^T * f(z, u)

% 1. Calculate the derivative lambda_dot = - dH/dz
dH_dz = jacobian(hamiltonian, z)';           % The function is only one, and the variables are more. As a result, I am expecting to obtain a vector of derivatives.
lmb_dot = -dH_dz;

% This will NOT be used here! we need to apply it only after the definition of x* (i.e the forward integration)
% 2. Calculate the value of lambda_f, i.e. lambda(t_f) = d(phi)/dz
% lmb_tf = jacobian(mayer, z)';                % The output is again a vector.

% This will NOT be used here! we need to apply it only after the definition of lambda* (i.e the backward integration)
% 3. Calculate the derivative dH/du
% dH_du = jacobian(hamiltonian, u)';           % The output is again a vector.

%% Discretize the time
% Define time and starting u
t0 = 0; % [s]
t1 = 15; % [s]
N = 10*t1; % number of steps N
Tu = linspace(t0, t1, N)'; % define the temporal discretized vector associated to u
time = linspace(t0, t1, N)'; % time discretization
% u_guess = ones(2, N)/4; % staring guessed control action as null vector
u_guess = ones(N, 2)*30;
% Prepare the ODE solution
% options = odeset('RelTol', 1e-4, 'AbsTol',[1e-4 1e-4 1e-4]); % define the accuracy of the ode45 solution

for ii = 1:max_iter
    %% Forward integration
    % Apply things 
    f_num = matlabFunction(f, 'Vars', {z, u});
    u_fun = @(t) interp1(Tu, u_guess, t, 'linear', 'extrap')';
    % Integrate the equation
    ode_sys = @(t, z) f_num(z, u_fun(t));
    [t_sol, z_sol] = ode45(ode_sys, time, z0);
    
    % This solution is highly dependent on the initial conditions z0
    % and this makes sense! Indeed, the control action is null, so the system
    % is not moving. 
    % Changing z0 implies a different behavior (as we can see from the plots),
    % but changing zf is not giving any difference, since there exists no
    % input.
    
    %% Backward integration
    % Up to now, we have only integrated forward.
    % We now need to integrate backward for the lambda.
    
    % 2. Define the final lambda
    zf_sol = z_sol(end, :).';   % extract the final state condition obtained with forward integration
    lmb_tf = P*(zf_sol - zf);   % defined as the derivative of the Mayer term wrt z_sol
    % lmb_dot = -dH_dz;
    time_back = flip(time);     % inverse
    
    % Backward integration
    lmb_dot_num = matlabFunction(lmb_dot, 'Vars', {lmb, z, u}); % We added also "z" as it is lmb_dot=lmb_dot(z)
    
    % Interpolate both functions (i.e. the variables) which are inside the matlabFunction
    u_fun = @(t) interp1(Tu, u_guess, t, 'linear', 'extrap')';
    z_fun = @(t) interp1(time, z_sol, t, 'linear', 'extrap')'; % We interpolate it because we need it to do in backward
    
    % Define the ODE to be solved
    ode_back = @(t, lmb) lmb_dot_num(lmb, z_fun(t), u_fun(t));  % we define lmb and t only because: t of what we integrate, lambda is the function to integrate
    % I also impose that my function has 2 of its 3 variables set at their optimal condition (i.e. z*, u*... but u* is not guaranteed... it must be guessed)
    
    % Calculate the ODE
    [t_back, lmb_sol] = ode45(ode_back, time_back, lmb_tf);   % lmb_tf acts as an initial condition although it's a final condition (thanks to time_back)
    
    %% Define the last optimal condition
    % 3. Define the components of the last optimal condition (i.e. L_u + lmb_sol.T * B = 0)
    dL_du_sym = jacobian(lagrangian, u);
    B_sym = jacobian(f, u);
    
    % Apply again matlabFunction
    dL_du_num = matlabFunction(dL_du_sym, 'Vars', {z, u});
    B_num = matlabFunction(B_sym, 'Vars', {z, u});
    
    % Define the derivative of the Hamiltonian wrt u (we use "lmb_sol" as we found them)
    dH_du = zeros(N, 2);

    for k = 1:N
        % Attenzione che t_back è inverso, bisogna allineare lmb_sol al tempo t_sol (forward)
        lmb_k = lmb_sol(N - k + 1, :)'; 
        z_k = z_sol(k, :)';
        u_k = u_guess(k, :)';
    
        dH_du(k, :) = dL_du_num(z_k, u_k) + lmb_k' * B_num(z_k, u_k); % B_num(z_k, u_k)' * lmb_k;
    end
    
    % Evaluate the norm
    dH_du_norm = norm(dH_du); % this gives us the norm 2. We must try with more norms and be able to explain why you choose one wrt others and their info.
    
    if dH_du_norm <= eps

        disp([num2str(ii), ': Optimality has been reached --> Final cost: ', num2str(dH_du_norm)]);
        break

    else
        disp([num2str(ii), ': Residual (', num2str(dH_du_norm), ') > Threshold (', num2str(eps), ')']);
        
        % Extraction and interpolation of the gradient
        gk1 = interp1(t_sol, dH_du(:, 1), Tu);  % First row of our dH/du
        gk2 = interp1(t_sol, dH_du(:, 2), Tu);  % Second row of our dH/du
        gk = [gk1, gk2]; % dimension: N x 2     % Our final dH/du; it is a matrix.

        % transform matrix into a vector (from (N x 2) to (2*N x 1))
        gk_vec = gk(:);                         
        u_guess_vec = u_guess(:);

        % pk_vec = -gk_vec;
        % u_new_vec = u_guess_vec + step1 * pk_vec;
        % u_old_vec = u_guess_vec;
        % g_old_vec = gk_vec;

        % First iteration: gradient descent method
        if ii == 1
            pk_vec = -gk_vec;
            u_new_vec = u_guess_vec + step1 * pk_vec;
            u_old_vec = u_guess_vec;
            g_old_vec = gk_vec;
        else
            % From second iteration on: LBFGS algorithm
            s = u_guess_vec - u_old_vec; 
            y = gk_vec - g_old_vec; 

            curv = s' * y;
            if curv > 1e-12 
                S_u = [S_u, s];
                Y_u = [Y_u, y];

                if size(S_u, 2) > mem 
                    S_u = S_u(:, end-mem+1:end);
                    Y_u = Y_u(:, end-mem+1:end);
                end
            end

            kS = size(S_u, 2);
            k = min([kS, mem]);

            if k == 0
                pk_vec = -gk_vec;
            else
                S = S_u(:, end-k+1:end); 
                Y = Y_u(:, end-k+1:end); 
                etha = zeros(k, 1); 
                rho  = zeros(k, 1); 
                q = gk_vec;

                % First loop L-BFGS
                for j = k:-1:1
                    ys = Y(:,j)' * S(:,j);
                    rho(j) = 1 / ys;
                    etha(j) = rho(j) * (S(:,j)' * q);
                    q = q - etha(j) * Y(:,j);
                end

                gamma = (S(:,k)' * Y(:,k)) / (Y(:,k)' * Y(:,k));
                h = gamma * q;

                % Second loop L-BFGS
                for j = 1:k
                    beta = rho(j) * (Y(:,j)' * h);
                    h = h + S(:,j) * (etha(j) - beta);
                end

                pk_vec = -h;
            end

            u_old_vec = u_guess_vec;
            g_old_vec = gk_vec;
            u_new_vec = u_guess_vec + step2 * pk_vec;
        end

        % Reshape u_guess to original dimension (N x 2)
        u_guess = reshape(u_new_vec, N, 2);
    end
end

%% Plot states and control over time
figure;
subplot(3,1,1);
plot(t_sol, z_sol(:,1), 'b', t_sol, z_sol(:,2), 'c--');
ylim('padded');
grid on; ylabel('Position [m]'); legend('$x(t)$', '$y(t)$', Location='best');

subplot(3,1,2);
plot(t_sol, z_sol(:,3), 'r');
ylim('padded');
grid on; ylabel('Velocity [m/s]'); legend('$v(t)$', Location='best');

subplot(3,1,3);
plot(time, u_guess(:, 1), 'm', time, u_guess(:, 2), 'g--');
ylim('padded');
grid on; xlabel('Time [s]'); ylabel('Control Action [N]'); legend('$u_1(t)$', '$u_2(t)$', Location='best');
sgtitle(['Iteration number: ', num2str(ii), '/', num2str(max_iter)]);

figure;
subplot(3,1,1);
plot(t_sol, z_sol(:,4), 'b', t_sol, z_sol(:,5), 'c--');
ylim([0, 2*pi]);
yticks(0:pi/2:2*pi);
grid on; ylabel('Angle [rad]'); legend('$\phi(t)$', '$\theta(t)$', Location='best');

subplot(3,1,2);
plot(t_sol, z_sol(:,6), 'r');
ylim('padded');
grid on; ylabel('Angular velocity [rad/s]'); legend('$\omega(t)$', Location='best');

subplot(3,1,3);
plot(time, u_guess(:, 1), 'm', time, u_guess(:, 2), 'g--');
ylim('padded');
grid on; xlabel('Time [s]'); ylabel('Control Action [N]'); legend('$u_1(t)$', '$u_2(t)$', Location='best');
sgtitle(['Iteration number: ', num2str(ii), '/', num2str(max_iter)]);

%% Plot hovercraft path 
figure;
hold on;
grid on; axis equal;

% 1. Draw the circle with the constraint by using the variables xc, yc and r which are on the workspace
theta_c = linspace(0, 2*pi, 200);
x_circle = xc + r * cos(theta_c);
y_circle = yc + r * sin(theta_c);
plot(x_circle, y_circle, 'r-');

% 2. Plot trajectory and initial and final points
plot(z_sol(:,1), z_sol(:,2), 'k:');
plot(z0(1), z0(2), 'go', 'MarkerFaceColor', 'g');
plot(zf(1), zf(2), 'ro', 'MarkerFaceColor', 'r');

% 3. Draw the scheme of the hovercraft at the initial position z0
x_init = z0(1); 
y_init = z0(2); 
theta_init = z0(5);

% Local coordinates of the segment in larghezza 
line_x_local = [0, 0];
line_y_local = [-l/2, l/2];

% Rotation matrix based on the orientation of phi_initial
R_phi = [cos(theta_init), -sin(theta_init); sin(theta_init), cos(theta_init)];

% Rotazione del segmento
line_rot = R_phi * [line_x_local; line_y_local];

% Translation to the initial position 
plot(x_init + line_rot(1,:), y_init + line_rot(2,:), 'k-');

% Arrow to indicate the direction of velocity phi
quiver(x_init, y_init, 0.8*cos(theta_init), 0.8*sin(theta_init), 0, 'Color', [0 0.5 0], 'MaxHeadSize', 0.5);

xlabel('x [m]'); ylabel('y [m]');
legend('Constraint Circle', 'Trajectory', 'Initial position', 'Target position', 'Hovercraft Body', 'Velocity', 'Location', 'best');
title('Hovercraft Trajectory and Obstacle Constraint');
subtitle(['Iteration ', num2str(ii), '/', num2str(max_iter)]);
hold off;

%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 2) DEFINE THE CONTROLLER FEEDBACK SYSTEM %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%


%% Nominal reference (coming from the result of optimal control control WITHOUT damping)
u_ff  = u_guess;      % feedforward (N x 2)
z_ref = z_sol;        % Reference trajectory (N x 6)


%% Model which considers the friction
mu_r = 0.01;   % Friction coefficient (I chose it)
eps_f = 0.01;   % [m/s] Regularization of tanh (I chose it)

% Put the new value which has the friction in the 3rd state
f_att = f;      % Copy the 6 original equations
f_att(3) = f(3) - mu_r*g*tanh(v/eps_f);   % Change only v_dot, i.e. the 3rd equation has an add. term

% Apply again the matlab function to make the equation as numerical (to deal with it with ode45)
f_att_num = matlabFunction(f_att, 'Vars', {z, u});


%% Plot with ONLY the feedforward on the constraint of the system

% Interpolate the control action u
u_fun = @(t) interp1(time, u_ff, t, 'linear', 'extrap')';

% Define the solution with ALSO the friction acting on the system
[~, z_att] = ode45(@(t, zz) f_att_num(zz, u_fun(t)), time, z0);

% Plot the figure
figure; 
hold on; 
grid on; 
axis equal;
plot(z_ref(:,1), z_ref(:,2), 'k--');
plot(z_att(:,1), z_att(:,2), 'b');
plot(zf(1), zf(2), 'ro', 'MarkerFaceColor', 'r');
legend('Reference', 'With friction, only feedforward', 'Target', 'Location', 'best');
xlabel('x [m]'); ylabel('y [m]');


%% Define the controller (so that the system can also impose to reach a certain solution)

% In our case, we aim at using the LQR; in order to implement it, we need
% to define the matrices A and B and solve the DRE.

% A = df/dx ; B = df/du

% We have already defined our new f (f_att); we need to apply the jacobian.

% A and B will be, obviously, matrices.
A = jacobian(f_att, z);
B = jacobian(f_att, u);
A_num = matlabFunction(A, 'Vars', {z, u});
B_num = matlabFunction(B, 'Vars', {z, u});

% Define the values of A and B for every possible nominal condition
A_all = zeros(6, 6, N);
B_all = zeros(6, 2, N);
for k = 1:N
    A_all(:,:,k) = A_num(z_ref(k,:)', u_ff(k,:)');
    B_all(:,:,k) = B_num(z_ref(k,:)', u_ff(k,:)');
end
% We found the values of A and B. Now, we must define our weight matrices
% lqr => u = -K * x ; K = -R^-1 * B * P ; 
% P' = - (A * P + P * A - P * B * R^-1 * B * P + Q)

% We define the weight matrices by using orange-apple rule:
dz_max = [0.05; 0.05; 0.2; 0.1; 0.1; 0.2];
du_max = [20; 20];                        
Q_lqr = diag(1./dz_max.^2);   % 6x6, associated to states
R_lqr = diag(1./du_max.^2);   % 2x2, associated to inputs
Qf_lqr = Q_lqr;                % 6x6, final cost

% Define A and B as a matrix and in terms of A(t) and B(t) (i.e. function of time) 
% IN THIS WAY => WE OBTAIN TIME VARIANT MATRICES
A_vec = reshape(A_all, 36, N).';   % N x 36
B_vec = reshape(B_all, 12, N).';   % N x 12
A_t = @(t) reshape(interp1(time, A_vec, t, 'linear', 'extrap'), 6, 6);
B_t = @(t) reshape(interp1(time, B_vec, t, 'linear', 'extrap'), 6, 2);

% Define the Differential Riccati equation; 
dre = @(t, s) riccati_rhs(s, A_t(t), B_t(t), Q_lqr, R_lqr);

opts = odeset('RelTol', 1e-6, 'AbsTol', 1e-8);
[~, S_sol] = ode45(dre, flip(time), Qf_lqr(:), opts);
S_sol = flipud(S_sol);             % re-order from t0 to tf

% Now that we have our DRE solved, we have our sol. From this, we can find
% our gain matrix.

% Find the gain matrix K (u = -R^-1 * B * P * x => K = R^-1 * B * P )
K_all = zeros(2, 6, N);
for k = 1:N
    S_k = reshape(S_sol(k,:), 6, 6);
    K_all(:,:,k) = R_lqr \ (B_all(:,:,k)' * S_k);
end

% Define the K as a matrix instead of as a tensor
K_vec = reshape(K_all, 2*6 , N).';

%% Apply the gain matrix to our system

A_cl = zeros(6, 6, N);
poles_cl = zeros(6, N);     

for k = 1:N
    A_cl(:,:,k)   = A_all(:,:,k) - B_all(:,:,k) * K_all(:,:,k);
    poles_cl(:,k) = eig(A_cl(:,:,k));
end

% We can see from the workspace that the eigenvalues are all negative. Our system is STABLE!

%% Nonlinear simulation with friction

% Define u, K and z in function of time and of the states 
u_ff_t  = @(t) interp1(time, u_ff, t, 'linear', 'extrap').';
K_t = @(t) reshape(interp1(time, K_vec, t, 'linear', 'extrap'), 2, 6);
z_ref_t = @(t) interp1(time, z_ref, t, 'linear', 'extrap').';
u_cl_t = @(t, zz) u_ff_t(t) - K_t(t) * (zz - z_ref_t(t));

% I put the perturbation of the initial state (optional)
dz0 = zeros(6, 1);   
z0_real = z0 + dz0;

% Define the solution in open loop and in closed loop
[~, z_ol] = ode45(@(t, zz) f_att_num(zz, u_ff_t(t)),     time, z0_real, opts);  % feedforward only
[~, z_cl] = ode45(@(t, zz) f_att_num(zz, u_cl_t(t, zz)), time, z0_real, opts);  % feedforward + LQR

% Define the solution in closed loop
u_cl = zeros(N, 2);
for k = 1:N
    u_cl(k,:) = u_cl_t(time(k), z_cl(k,:).').';
end


%% Plot of the path
figure; hold on; grid on; axis equal;
plot(x_circle, y_circle, 'r-');
plot(z_ref(:,1), z_ref(:,2), 'k--');
plot(z_ol(:,1),  z_ol(:,2),  'm');
plot(z_cl(:,1),  z_cl(:,2),  'b');
plot(zf(1), zf(2), 'ro', 'MarkerFaceColor', 'r');
xlabel('x [m]'); ylabel('y [m]');
legend('Obstacle', 'Reference', 'Feedforward only', 'Feedforward + LQR', 'Target', 'Location', 'best');
title('Trajectory tracking with friction');


%% Plot of the control inputs
figure;
for i = 1:2
    subplot(2,1,i); grid on; hold on;
    plot(time, u_ff(:,i), 'k--', time, u_cl(:,i), 'b');
    ylabel(sprintf('$u_%d$ [N]', i)); xlabel('Time [s]');
    legend('Feedforward', 'Feedforward + LQR', 'Location', 'best');
end
sgtitle('Control inputs');


%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% LEUNBERGER OBSERVER %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% Define the output matrix 
% The initial conditions are now uncertain and there are noisy measurements for the position and the angles. 
% The other states are missing


% Our LQR has been already defined and we are fine with that. What we must
% do in our case is to deal properly with the "place" function to custom
% its position in the best way we can.

% First, let us defined the changes which now exist on our system:
% 1) x0, y0 phi0, theta0 = noisy
% 2) z0 = uncertain
% 3) other states are missing

% y_measurement = C * z + noise

% Define the matrix C (output matrix)
C = [1 0 0 0 0 0;    % x
     0 1 0 0 0 0;    % y
     0 0 0 1 0 0;    % phi
     0 0 0 0 1 0];   % theta


%% Define the noise n(t)
% Standard deviation of the noise (I chose it)
std_dev_noise = [0.05; 0.05; 0.02; 0.02];   % [m; m; rad; rad]

rng(1); % we fix the seed, so that the results are always the same

% The noise is generated BEFORE the integration: if we put randn inside the
% ODE, ode45 would see a different function at every call.

% Define the noise
noise = randn(N, 4) .* std_dev_noise.';    % N x 4

% Define n(t) through, as always, interpolation
noise_t = @(t) interp1(time, noise, t, 'linear', 'extrap').';


%% Define the uncertain initial condition

% The real system does NOT start exactly from z0 (we don't know where it starts)
dz0 = [0.1; 0.1; 0.1; 0.1; 0.1; 0.05] .* randn(6, 1);
z0_true = z0 + dz0;

% Initial guess of the observer: for the measured states we use the first
% measurement, for the missing ones (v, omega) we use the nominal value

% Define the "y0_hat"
y0_measurement = C * z0_true + noise(1, :).'; % y = cx_hat + n

% Define z0_hat
z0_hat = [y0_measurement(1);
          y0_measurement(2);
          z_ref(1, 3);        % it is missing, so we cannot estimate it
          y0_measurement(3);
          y0_measurement(4);
          z_ref(1, 6)];       % it is missing, so we cannot estimate it


%% Check of the observability (Necessary condition)
% Before designing the observer, we must verify that we can reconstruct all
% the 6 states from the 4 measurements, for every nominal condition
rank_obs = zeros(N, 1);
for k = 1:N
    rank_obs(k) = rank(obsv(A_all(:,:,k), C));
end
disp(['Minimum rank of the observability matrix: ', num2str(min(rank_obs)), ' (number of states: 6)']);


%% Define the observer gain

% I choose the poles that I want for the observer (I want them stable so that they converge as t->inf and I want them faster than LQR; 
% to know if they are faster that the LQR but not too much otherwise there is too much noise, I checked the table)
observer_poles = [-2, -2.2, -2.4, -2.6, -2.8, -3];

% "place" is made for the controller (A - B*K), so we use the duality: A -> A', B -> C', K -> K0'

% Define the matrix K0, i.e. the one associated to the error
K0_all = zeros(6, 4, N);
poles_observer = zeros(6, N);
for k = 1:N
    K0_all(:,:,k) = place(A_all(:,:,k)', C', observer_poles)';     % Given A and C, we want K such that the poles are observer_poles    
    poles_observer(:,k) = eig(A_all(:,:,k) - K0_all(:,:,k) * C);   % Find the poles of the observer (A- B*K0)
end
disp(['Maximum real part of the observer poles: ', num2str(max(real(poles_observer(:))))]);

% Define K0 as a matrix and in function of time (as we did for K)
K0_vec = reshape(K0_all, 6*4, N).';   % N x 24
K0_t = @(t) reshape(interp1(time, K0_vec, t, 'linear', 'extrap'), 6, 4);


%% Nonlinear simulation with friction: observer + LQR

% Define the observer ode
observer_ode = @(t, X) [f_att_num(X(1:6),  u_cl_t(t, X(7:12)));             % real system           (z_dot = f)
                   f_att_num(X(7:12), u_cl_t(t, X(7:12))) + ...             % model of the observer (z_hat_dot = f + K0[y-Cz_hat]
                   K0_t(t) * (C * X(1:6) + noise_t(t) - C * X(7:12))];      % correction
 
% Solve the ODE
[~, X_sol] = ode45(observer_ode, time, [z0_true; z0_hat], opts);  

% Define the z_observer
z_obs = X_sol(:, 1:6);     % real states

% Define the z_estimated
z_hat = X_sol(:, 7:12);    % estimated states

% Control action applied to the system
u_observer = zeros(N, 2);
for k = 1:N
    u_observer(k,:) = u_cl_t(time(k), z_hat(k,:).').';
end

% Measurements and estimation error
y_meas = z_obs * C.' + noise;   % N x 4
err = z_obs - z_hat;            % N x 6


%% Results

% For comparison: ideal case, in which the LQR knows all the real states
[~, z_fs] = ode45(@(t, zz) f_att_num(zz, u_cl_t(t, zz)), time, z0_true, opts);

% The RMS error is computed after 2 s, i.e. without the initial transient
rms_err = sqrt(mean(err(time >= 2, :).^2, 1));
state_names = {'x', 'y', 'v', 'phi', 'theta', 'omega'};
for i = 1:6
    disp(['RMS estimation error of ', state_names{i}, ': ', num2str(rms_err(i))]);
end
disp(['Final position error (observer + LQR):   ', num2str(norm(z_obs(end,1:2).' - zf(1:2))), ' m']);
disp(['Final position error (full state + LQR): ', num2str(norm(z_fs(end,1:2).'  - zf(1:2))), ' m']);


%% Plot of the path
figure; hold on; grid on; axis equal;
plot(x_circle, y_circle, 'r-');
plot(y_meas(:,1), y_meas(:,2), '.', 'Color', [0.6 0.6 0.6], 'MarkerSize', 8);
plot(z_ref(:,1), z_ref(:,2), 'k--');
plot(z_fs(:,1),  z_fs(:,2),  'm');
plot(z_obs(:,1), z_obs(:,2), 'b');
plot(z_hat(:,1), z_hat(:,2), 'g:');
plot(zf(1), zf(2), 'ro', 'MarkerFaceColor', 'r');
xlabel('x [m]'); ylabel('y [m]');
legend('Obstacle', 'Measurements', 'Reference', 'Full state + LQR', 'Observer + LQR', 'Estimate', 'Target', 'Location', 'best');
title('Observer integrated in the feedback loop');


%% Plot of the states: real vs estimated
y_labels = {'$x$ [m]', '$y$ [m]', '$v$ [m/s]', '$\phi$ [rad]', '$\theta$ [rad]', '$\omega$ [rad/s]'};
idx_meas = [1 2 4 5];   % states which are measured

figure;
for i = 1:6
    subplot(3,2,i); hold on; grid on;
    j = find(idx_meas == i);
    if ~isempty(j)
        h_meas = plot(time, y_meas(:,j), '.', 'Color', [0.6 0.6 0.6], 'MarkerSize', 8);
    end
    h_true = plot(time, z_obs(:,i), 'b');
    h_hat  = plot(time, z_hat(:,i), 'r--');
    ylabel(y_labels{i}); xlabel('Time [s]');
    if i == 1
        legend([h_meas, h_true, h_hat], 'Measured', 'Real', 'Estimated', 'Location', 'best');
    end
end
sgtitle('Real and estimated states');


%% Plot of the estimation error
figure;
for i = 1:6
    subplot(3,2,i); hold on; grid on;
    plot(time, err(:,i), 'b');
    yline(0, 'k--');
    ylabel(y_labels{i}); xlabel('Time [s]');
end
sgtitle('Estimation error $z - \hat{z}$', 'Interpreter', 'latex');


%% Plot of the control inputs
figure;
for i = 1:2
    subplot(2,1,i); grid on; hold on;
    plot(time, u_ff(:,i), 'k--', time, u_observer(:,i), 'b');
    ylabel(sprintf('$u_%d$ [N]', i)); xlabel('Time [s]');
    legend('Feedforward', 'Feedforward + LQR on $\hat{z}$', 'Location', 'best');
end
sgtitle('Control inputs with the observer');



%% %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% FRICTION OBSERVER %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% Define the augmented system
% The friction coefficient is unknown: we add it as a 7th state (mu_dot = 0)

% Define mu as a new variable
syms mu real
z_aug = [z; mu];

% Put the unknown friction in the 3rd state
f_aug = [f; 0];
f_aug(3) = f(3) - mu*g*tanh(v/eps_f);
f_aug_num = matlabFunction(f_aug, 'Vars', {z_aug, u});

% Define the matrix A of the augmented system (it does not depend on mu)
A_aug_num = matlabFunction(jacobian(f_aug, z_aug), 'Vars', {z_aug, u});

% Define the matrix C (mu is not measured)
C_aug = [C, zeros(4,1)];


%% Check of the observability and define the observer gain

% We use the Kalman filter gain (it handles the noise better than "place")
Rn = diag(std_dev_noise.^2) * (time(2) - time(1));       % measurement noise
Qn = diag([1e-5, 1e-5, 1e-4, 1e-5, 1e-5, 1e-4, 1e-6]);   % model noise (last one is mu)

% Define the observer matrix K0 by using "lqr" with the duality
K0_aug_all = zeros(7, 4, N);
rank_obs_aug = zeros(N, 1);
for k = 1:N
    A_k = A_aug_num([z_ref(k,:)'; 0], u_ff(k,:)');
    rank_obs_aug(k) = rank(obsv(A_k, C_aug));
    K0_aug_all(:,:,k) = lqr(A_k', C_aug', Qn, Rn)';
end
disp(['Minimum rank of the observability matrix: ', num2str(min(rank_obs_aug)), ' (number of states: 7)']);

% Define K0 as a matrix (no more as a tensor) and in function of time A(t), B(t)
K0_aug_vec = reshape(K0_aug_all, 7*4, N).';   % N x 28
K0_aug_t = @(t) reshape(interp1(time, K0_aug_vec, t, 'linear', 'extrap'), 7, 4);


%% Nonlinear simulation with friction: observer + LQR

% Initial guess of the observer: we do not know the friction, so we start from 0
z0_hat_aug = [z0_hat; 0];

% Define the observer ode
observer_aug_ode = @(t, X) [f_att_num(X(1:6), u_cl_t(t, X(7:12)));                 % real system
    f_aug_num(X(7:13), u_cl_t(t, X(7:12))) + ...                                   % model of the observer
    K0_aug_t(t) * (C * X(1:6) + noise_t(t) - C * X(7:12))];                        % correction

% Solve the ODE
[~, X_aug] = ode45(observer_aug_ode, time, [z0_true; z0_hat_aug], opts);

% Cut the solution in three parts:

% Real states
z_obs3 = X_aug(:, 1:6);     

% Estimated states
z_hat3 = X_aug(:, 7:12);    

% Estimated friction coefficient
mu_hat = X_aug(:, 13);     


%% Results
disp(['Real friction coefficient:      ', num2str(mu_r)]);
disp(['Estimated friction coefficient: ', num2str(mean(mu_hat(time >= 8)))]);   % mean after the transient
disp(['Final position error: ', num2str(norm(z_obs3(end,1:2).' - zf(1:2))), ' m']);

% Plot of the friction coefficient
figure; hold on; grid on;
plot(time, mu_r*ones(N,1), 'k--', time, mu_hat, 'b');
xlabel('Time [s]'); ylabel('$\mu_r$ [-]');
legend('Real', 'Estimated', 'Location', 'best');
title('Estimation of the friction coefficient');

% Plot of the path
figure; hold on; grid on; axis equal;
plot(x_circle, y_circle, 'r-');
plot(z_ref(:,1), z_ref(:,2), 'k--');
plot(z_obs3(:,1), z_obs3(:,2), 'b');
plot(z_hat3(:,1), z_hat3(:,2), 'g:');
plot(zf(1), zf(2), 'ro', 'MarkerFaceColor', 'r');
xlabel('x [m]'); ylabel('y [m]');
legend('Obstacle', 'Reference', 'Observer + LQR', 'Estimate', 'Target', 'Location', 'best');