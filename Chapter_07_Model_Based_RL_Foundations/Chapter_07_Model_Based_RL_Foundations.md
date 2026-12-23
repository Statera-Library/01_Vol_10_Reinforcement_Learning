**Volume 10. Reinforcement Learning**


# 07. Model Based RL Foundations

## 07.00 Model Based vs Model Free

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

Reinforcement Learning (RL) can be divided into two fundamental approaches: Model-Based Reinforcement Learning and Model-Free Reinforcement Learning. Both approaches aim to discover an optimal policy that maximizes expected cumulative rewards through interactions with an environment. However, they differ significantly in how an agent acquires knowledge, predicts future consequences, evaluates alternative actions, and improves its decision-making capabilities.

In Model-Free Reinforcement Learning, an agent learns a policy or value function directly from experience without explicitly constructing or using a predictive model of the environment. The agent observes states, selects actions, receives rewards, and updates its internal knowledge according to observed outcomes. Through repeated interactions, it gradually identifies effective behaviors without explicitly predicting how the environment will respond to each possible action.

Model-Based Reinforcement Learning introduces an explicit representation of environmental dynamics into the learning and decision-making process. This representation, known as an environment model, describes how the environment transitions between states and generates rewards in response to actions. By utilizing this model, an agent can evaluate hypothetical experiences and investigate potential future outcomes before executing actions in the actual environment.

Within the Markov Decision Process (MDP) framework, an environment model generally consists of a state transition probability function and a reward function. The transition function describes the probability of reaching a particular next state given the current state and action. The reward function represents the expected immediate reward associated with a transition. Together, these components provide the mathematical foundation for predictive planning.

Model-Free methods include Monte Carlo Learning, Temporal Difference Learning, SARSA, and Q-Learning. These algorithms estimate expected returns using sampled experiences rather than explicitly evaluating environmental transition probabilities. For example, Q-Learning updates action-value estimates using observed rewards and estimated future values, allowing the agent to improve its decisions without constructing a separate environment model.

Classical Dynamic Programming represents a foundational Model-Based approach because it assumes that environmental transition probabilities and reward functions are available. Policy Evaluation, Policy Iteration, and Value Iteration exploit this knowledge to calculate expected returns and improve policies. However, exact Dynamic Programming becomes computationally challenging when state and action spaces become large, continuous, or difficult to characterize.

An environment model may be provided in advance through mathematical equations, physical principles, engineering specifications, or simulation systems. Alternatively, it may be learned from collected interaction data. Learning an environment model transforms part of the reinforcement learning problem into a supervised learning problem, where observed states and actions serve as inputs and subsequent states or rewards serve as prediction targets.

One major advantage of Model-Based Reinforcement Learning is its potential for improved sample efficiency. Instead of relying exclusively on direct environmental interactions, an agent can generate simulated experiences using its internal model. A relatively small collection of real experiences may therefore support numerous planning operations and policy updates, reducing the amount of physical experimentation required to achieve satisfactory performance.

Planning is a central capability of Model-Based Reinforcement Learning. An agent can generate candidate action sequences, predict their consequences, estimate cumulative rewards, and select promising actions. This process enables prospective decision-making rather than relying entirely on previously learned responses. Planning is particularly valuable when immediate decisions influence future opportunities, operational constraints, or long-term system performance.

Despite these advantages, Model-Based methods introduce the challenge of model accuracy. An imperfect environment model may produce predictions that differ from actual environmental behavior. When predicted states are repeatedly used as inputs for subsequent predictions, small inaccuracies can accumulate across multiple time steps. This phenomenon, known as compounding error, can significantly reduce the reliability of long-horizon planning.

Model bias occurs when an agent optimizes its behavior according to an inaccurate representation of the environment. A policy may exploit unrealistic predictions or select actions that appear beneficial within the learned model but perform poorly in reality. Managing model bias requires continuous validation, representative training data, uncertainty estimation, and appropriate limitations on the duration and extent of simulated experience.

Model-Free Reinforcement Learning avoids explicit environment-model prediction errors because it updates its knowledge directly from observed transitions. However, this does not eliminate estimation errors, exploration difficulties, or instability during learning. Model-Free methods may require substantial interaction data, particularly when rewards are sparse, environmental dynamics are complex, or effective behaviors depend on long sequences of coordinated actions.

The distinction between these approaches is not necessarily absolute. The Dyna framework integrates direct reinforcement learning, environment-model learning, and planning within a unified architecture. Dyna-Q performs value updates using both actual and simulated experiences. Extensions such as Dyna-Q+ and Prioritized Sweeping further improve exploration or planning efficiency by determining which simulated transitions deserve additional computational attention.

Model Predictive Control (MPC) provides another important connection between environmental modeling and sequential decision-making. MPC predicts future system behavior over a finite planning horizon, optimizes a candidate action sequence, and executes its first action. The planning process is repeated after receiving updated observations, allowing the controller to compensate for disturbances and differences between predicted and actual environmental states.

In robotics and autonomous systems, Model-Based Reinforcement Learning is especially attractive because physical interactions consume time, energy, and mechanical resources. Predictive models can support trajectory evaluation, motion control, and constraint-aware decision-making before physical execution. Model-Free policies, meanwhile, can provide computationally efficient action selection after training, making hybrid architectures valuable for real-time robotic applications.

The selection between Model-Based and Model-Free approaches depends on sample availability, environmental complexity, computational resources, model reliability, and operational requirements. These foundations establish the basis for environment modeling, multi-step prediction, Model Predictive Control, the Dyna framework, and World Models, while providing a conceptual bridge toward advanced Model-Based Deep Reinforcement Learning and embodied intelligence.

강화학습(Reinforcement Learning, RL)은 모델 기반 강화학습(Model-Based Reinforcement Learning)과 모델 프리 강화학습(Model-Free Reinforcement Learning)이라는 두 가지 기본적인 접근 방식으로 구분할 수 있다. 두 접근 방식 모두 환경(Environment)과의 상호작용을 통해 기대 누적 보상(Expected Cumulative Reward)을 최대화하는 최적 정책(Optimal Policy)을 발견하는 것을 목표로 한다. 그러나 에이전트(Agent)가 지식을 획득하고, 미래 결과를 예측하며, 대안 행동을 평가하고, 의사결정 능력을 향상시키는 방식에서는 상당한 차이가 존재한다.

모델 프리 강화학습(Model-Free Reinforcement Learning)에서 에이전트는 환경에 대한 예측 모델(Predictive Model)을 명시적으로 구축하거나 사용하지 않고 경험으로부터 정책(Policy) 또는 가치 함수(Value Function)를 직접 학습한다. 에이전트는 상태(State)를 관찰하고, 행동(Action)을 선택하며, 보상(Reward)을 수신하고, 관찰된 결과에 따라 내부 지식을 갱신한다. 반복적인 상호작용을 통해 각각의 가능한 행동에 환경이 어떻게 반응할지를 명시적으로 예측하지 않고도 효과적인 행동 방식을 점진적으로 발견한다.

모델 기반 강화학습(Model-Based Reinforcement Learning)은 학습 및 의사결정 과정에 환경 동역학(Environmental Dynamics)에 대한 명시적인 표현을 도입한다. 환경 모델(Environment Model)이라고 불리는 이러한 표현은 환경이 행동에 반응하여 상태 간에 어떻게 전이하고 보상을 생성하는지를 설명한다. 에이전트는 이러한 모델을 활용하여 실제 환경에서 행동을 실행하기 전에 가상 경험(Hypothetical Experience)을 평가하고 잠재적인 미래 결과를 탐색할 수 있다.

마르코프 결정 과정(Markov Decision Process, MDP) 프레임워크에서 환경 모델은 일반적으로 상태 전이 확률 함수(State Transition Probability Function)와 보상 함수(Reward Function)로 구성된다. 상태 전이 함수는 현재 상태와 행동이 주어졌을 때 특정한 다음 상태에 도달할 확률을 나타낸다. 보상 함수는 상태 전이와 관련된 기대 즉시 보상(Expected Immediate Reward)을 나타낸다. 이러한 구성 요소들은 예측 기반 계획(Predictive Planning)을 위한 수학적 기반을 제공한다.

모델 프리 방법(Model-Free Methods)에는 몬테카를로 학습(Monte Carlo Learning), 시간차 학습(Temporal Difference Learning), SARSA 및 Q-학습(Q-Learning)이 포함된다. 이러한 알고리즘은 환경의 상태 전이 확률을 명시적으로 평가하는 대신 표본 경험(Sampled Experience)을 활용하여 기대 반환값(Expected Return)을 추정한다. 예를 들어, Q-학습은 관찰된 보상과 추정된 미래 가치를 활용하여 행동 가치(Action Value)를 갱신함으로써 별도의 환경 모델을 구축하지 않고도 에이전트의 의사결정 능력을 향상시킨다.

고전적 동적 계획법(Classical Dynamic Programming)은 환경의 상태 전이 확률과 보상 함수를 사용할 수 있다고 가정하기 때문에 대표적인 모델 기반 접근 방식에 해당한다. 정책 평가(Policy Evaluation), 정책 반복(Policy Iteration), 가치 반복(Value Iteration)은 이러한 지식을 활용하여 기대 반환값을 계산하고 정책을 개선한다. 그러나 상태 공간(State Space)과 행동 공간(Action Space)이 크거나 연속적이거나 특성을 정의하기 어려운 경우, 정확한 동적 계획법(Exact Dynamic Programming)은 상당한 계산상의 어려움에 직면한다.

환경 모델은 수학적 방정식(Mathematical Equation), 물리적 원리(Physical Principle), 공학적 사양(Engineering Specification) 또는 시뮬레이션 시스템(Simulation System)을 통해 사전에 제공될 수 있다. 또는 수집된 상호작용 데이터(Interaction Data)로부터 학습될 수도 있다. 환경 모델을 학습하는 과정은 강화학습 문제의 일부를 지도학습(Supervised Learning) 문제로 변환하며, 관찰된 상태와 행동은 입력으로 사용되고 이후의 상태 또는 보상은 예측 목표(Prediction Target)로 사용된다.

모델 기반 강화학습의 주요 장점 중 하나는 표본 효율성(Sample Efficiency)을 향상시킬 수 있다는 것이다. 에이전트는 직접적인 환경 상호작용에만 의존하는 대신 내부 모델(Internal Model)을 활용하여 시뮬레이션 경험(Simulated Experience)을 생성할 수 있다. 따라서 상대적으로 적은 실제 경험을 통해서도 다수의 계획 연산(Planning Operation)과 정책 갱신(Policy Update)을 수행할 수 있으며, 만족스러운 성능을 달성하기 위해 필요한 물리적 실험의 양을 줄일 수 있다.

계획(Planning)은 모델 기반 강화학습의 핵심 능력이다. 에이전트는 후보 행동 시퀀스(Candidate Action Sequence)를 생성하고, 그 결과를 예측하며, 누적 보상을 추정하고, 유망한 행동을 선택할 수 있다. 이러한 과정은 이전에 학습한 반응에 전적으로 의존하는 대신 미래를 고려한 의사결정(Prospective Decision-Making)을 가능하게 한다. 계획은 현재의 의사결정이 미래의 기회, 운영 제약 조건(Operational Constraint) 또는 장기적인 시스템 성능에 영향을 미치는 상황에서 특히 중요하다.

이러한 장점에도 불구하고 모델 기반 방법은 모델 정확도(Model Accuracy)라는 과제를 수반한다. 불완전한 환경 모델은 실제 환경의 동작과 다른 예측 결과를 생성할 수 있다. 예측된 상태가 이후 예측의 입력으로 반복적으로 사용되면 작은 부정확성도 여러 시간 단계(Time Step)에 걸쳐 누적될 수 있다. 이러한 현상을 누적 오차(Compounding Error)라고 하며, 장기 예측 계획(Long-Horizon Planning)의 신뢰성을 크게 저하시킬 수 있다.

모델 편향(Model Bias)은 에이전트가 부정확한 환경 표현을 기반으로 자신의 행동을 최적화할 때 발생한다. 정책은 비현실적인 예측 결과를 이용하거나 학습된 모델에서는 유리하지만 실제 환경에서는 낮은 성능을 나타내는 행동을 선택할 수 있다. 모델 편향을 관리하기 위해서는 지속적인 검증(Continuous Validation), 대표성 있는 학습 데이터(Representative Training Data), 불확실성 추정(Uncertainty Estimation), 그리고 시뮬레이션 경험의 기간과 범위에 대한 적절한 제한이 필요하다.

모델 프리 강화학습은 관찰된 상태 전이로부터 지식을 직접 갱신하기 때문에 명시적인 환경 모델의 예측 오차(Prediction Error)를 피할 수 있다. 그러나 이것이 추정 오차(Estimation Error), 탐색의 어려움(Exploration Difficulty) 또는 학습 과정의 불안정성(Training Instability)을 제거한다는 의미는 아니다. 특히 보상이 희소하거나 환경 동역학이 복잡하거나 효과적인 행동이 장기간의 연속적인 협조 행동에 의존하는 경우, 모델 프리 방법은 상당한 양의 상호작용 데이터를 필요로 할 수 있다.

두 접근 방식의 구분이 반드시 절대적인 것은 아니다. 다이나 프레임워크(Dyna Framework)는 직접 강화학습(Direct Reinforcement Learning), 환경 모델 학습(Environment Model Learning), 계획(Planning)을 하나의 통합 아키텍처(Unified Architecture)로 결합한다. Dyna-Q는 실제 경험과 시뮬레이션 경험을 모두 활용하여 가치 갱신(Value Update)을 수행한다. Dyna-Q+와 우선순위 스위핑(Prioritized Sweeping)과 같은 확장 방법은 어떤 시뮬레이션 상태 전이에 추가적인 계산 자원을 할당할지를 결정함으로써 탐색 효율성 또는 계획 효율성을 더욱 향상시킨다.

모델 예측 제어(Model Predictive Control, MPC)는 환경 모델링과 순차적 의사결정(Sequential Decision-Making)을 연결하는 또 다른 중요한 방법이다. MPC는 유한한 계획 지평(Planning Horizon)에 걸쳐 미래 시스템의 동작을 예측하고, 후보 행동 시퀀스를 최적화하며, 그중 첫 번째 행동을 실행한다. 이후 갱신된 관측값(Observation)을 수신하면 계획 과정을 반복함으로써 제어기가 외란(Disturbance)과 예측된 환경 상태 및 실제 환경 상태 간의 차이를 보상할 수 있도록 한다.

로봇공학(Robotics)과 자율 시스템(Autonomous System)에서 모델 기반 강화학습은 물리적 상호작용에 시간, 에너지 및 기계적 자원이 소비되기 때문에 특히 매력적인 접근 방식이다. 예측 모델은 물리적 실행 이전에 궤적 평가(Trajectory Evaluation), 모션 제어(Motion Control), 제약 조건을 고려한 의사결정(Constraint-Aware Decision-Making)을 지원할 수 있다. 한편, 모델 프리 정책은 학습 이후 계산 효율적인 행동 선택(Action Selection)을 제공할 수 있으므로 하이브리드 아키텍처(Hybrid Architecture)는 실시간 로봇 응용 분야에서 중요한 가치를 가진다.

모델 기반 접근 방식과 모델 프리 접근 방식의 선택은 표본 가용성(Sample Availability), 환경 복잡성(Environmental Complexity), 계산 자원(Computational Resource), 모델 신뢰성(Model Reliability) 및 운영 요구사항(Operational Requirement)에 따라 달라진다. 이러한 기초 개념은 환경 모델링(Environment Modeling), 다단계 예측(Multi-Step Prediction), 모델 예측 제어(Model Predictive Control), 다이나 프레임워크(Dyna Framework), 월드 모델(World Model)을 이해하기 위한 기반을 확립하며, 고급 모델 기반 심층 강화학습(Model-Based Deep Reinforcement Learning)과 체화 지능(Embodied Intelligence)으로 발전하기 위한 개념적 연결 고리를 제공한다.

## 07.01 Environment Modeling [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

Environment modeling is a fundamental component of Model-Based Reinforcement Learning that enables an agent to predict how an environment responds to its actions. Instead of relying exclusively on direct interactions, the agent constructs or utilizes a mathematical representation of environmental dynamics. This representation supports future state prediction, reward estimation, planning, and the generation of simulated experiences for policy improvement.

Within the Markov Decision Process (MDP) framework, an environment model represents the relationship between the current state, the selected action, the resulting next state, and the associated reward. A transition model estimates the probability distribution of subsequent states, while a reward model estimates immediate rewards. Together, these components allow an agent to approximate environmental behavior without executing every possible action in the actual environment.

Environment models can be classified into deterministic and stochastic models. A deterministic model predicts a specific next state for a given state-action pair, whereas a stochastic model represents multiple possible outcomes through probability distributions. Deterministic models are suitable for relatively predictable systems, while stochastic models are necessary when environmental behavior involves disturbances, uncertainty, or inherently probabilistic transitions.

Environment models may also be categorized as analytical, data-driven, or hybrid models. Analytical models describe system behavior using mathematical equations and established physical principles. Data-driven models learn environmental relationships directly from observed experiences. Hybrid models combine physical knowledge with learned corrections, allowing the system to preserve known structural properties while compensating for unmodeled dynamics and parameter uncertainties.

Learning an environment model typically involves collecting transition samples containing current states, actions, next states, and rewards. These samples form a training dataset for supervised learning. The model is optimized by minimizing discrepancies between predicted and observed outcomes. Depending on the complexity of the environment, linear regression, polynomial approximation, probabilistic models, or neural networks may be employed to represent transition dynamics.

Predicting state differences rather than absolute next states is a common modeling strategy in continuous control environments. The model estimates how the current state changes in response to an action, and the predicted difference is added to the current state. This residual prediction approach can simplify learning when consecutive states are strongly correlated, although its effectiveness depends on state representation, normalization, and environmental dynamics.

The InvertedPendulum environment, associated with model W00, provides a foundational benchmark for continuous environment modeling. Its dynamics involve maintaining an unstable pendulum in an upright position through controlled horizontal forces. By learning relationships among positions, velocities, angles, and applied actions, an environment model can predict subsequent system states and support the evaluation of potential stabilization strategies.

The HalfCheetah environment, associated with model W01, introduces a substantially more complex modeling problem involving articulated body dynamics and continuous locomotion. Multiple joints, actuator forces, body velocities, and ground interactions influence future states. Learning an accurate model requires capturing nonlinear relationships across interconnected mechanical components while maintaining sufficient prediction accuracy under diverse movement conditions.

The quality of an environment model depends strongly on the coverage and diversity of its training dataset. Experiences collected under a limited policy may represent only a small portion of the state-action space. Consequently, the model may perform accurately within familiar operating regions but generate unreliable predictions under unfamiliar conditions. Exploration and iterative data collection are therefore essential for improving generalization and reducing distribution shifts.

Single-step prediction evaluates whether an environment model can accurately estimate the next state from the current observed state and action. Although low single-step prediction error is desirable, it does not necessarily guarantee reliable long-term predictions. During actual planning, the model frequently receives its own predicted states as subsequent inputs, creating a recursive process that differs from conventional supervised training conditions.

Multi-step prediction extends environment modeling by recursively applying the learned transition function over a sequence of future actions. Starting from an observed initial state, the model predicts the next state and then uses that prediction to estimate subsequent states. This procedure generates a simulated trajectory that enables an agent to investigate future consequences, estimate cumulative rewards, and compare alternative action sequences before execution.

Compounding error, examined through model W02, occurs when inaccuracies introduced during early predictions propagate through subsequent prediction steps. Even a relatively accurate single-step model may produce substantial deviations over longer horizons. Nonlinear dynamics, unstable operating conditions, and sensitivity to initial states can accelerate this accumulation, causing simulated trajectories to diverge significantly from actual environmental behavior.

Several techniques can reduce compounding error and improve multi-step prediction reliability. Multi-step training objectives directly penalize prediction discrepancies across extended trajectories rather than focusing exclusively on immediate transitions. Shorter simulation horizons, periodic correction using actual observations, model ensembles, and uncertainty-aware predictions can further reduce the influence of inaccurate forecasts on downstream planning and policy optimization.

Environment model evaluation should therefore consider both single-step accuracy and multi-step trajectory consistency. Appropriate evaluation metrics include state prediction error, reward prediction error, trajectory deviation, and prediction error as a function of horizon length. Testing on previously unseen trajectories and comparing predicted outcomes against actual environment responses help identify model limitations, generalization failures, and unreliable operating regions.

In robotics and autonomous systems, reliable environment modeling supports motion prediction, stability analysis, energy optimization, and constraint-aware control. However, physical disturbances, sensor noise, actuator delays, friction variations, and changing payloads can introduce discrepancies between learned models and actual systems. Continuous model validation and controlled adaptation are necessary to maintain reliable predictions under changing operational conditions.

Environment modeling ultimately establishes the predictive foundation for Model-Based Reinforcement Learning. The progression from InvertedPendulum to HalfCheetah demonstrates how modeling complexity increases with environmental dimensionality and mechanical interactions, while multi-step prediction reveals the importance of managing accumulated errors. These concepts provide the essential foundation for Model Predictive Control, the Dyna framework, and advanced World Models.

환경 모델링(Environment Modeling)은 에이전트(Agent)가 자신의 행동에 환경이 어떻게 반응하는지를 예측할 수 있도록 하는 모델 기반 강화학습(Model-Based Reinforcement Learning)의 핵심 구성 요소이다. 에이전트는 직접적인 상호작용에만 의존하는 대신 환경 동역학(Environmental Dynamics)에 대한 수학적 표현을 구축하거나 활용한다. 이러한 표현은 미래 상태 예측(Future State Prediction), 보상 추정(Reward Estimation), 계획(Planning), 그리고 정책 개선(Policy Improvement)을 위한 시뮬레이션 경험(Simulated Experience)의 생성을 지원한다.

마르코프 결정 과정(Markov Decision Process, MDP) 프레임워크에서 환경 모델(Environment Model)은 현재 상태(Current State), 선택된 행동(Selected Action), 결과로 나타나는 다음 상태(Next State), 그리고 관련 보상(Reward) 간의 관계를 표현한다. 상태 전이 모델(Transition Model)은 이후 상태의 확률 분포(Probability Distribution)를 추정하며, 보상 모델(Reward Model)은 즉시 보상(Immediate Reward)을 추정한다. 이러한 구성 요소를 결합함으로써 에이전트는 실제 환경에서 가능한 모든 행동을 실행하지 않고도 환경의 동작을 근사할 수 있다.

환경 모델은 결정론적 모델(Deterministic Model)과 확률적 모델(Stochastic Model)로 구분할 수 있다. 결정론적 모델은 주어진 상태-행동 쌍(State-Action Pair)에 대해 특정한 다음 상태를 예측하는 반면, 확률적 모델은 확률 분포를 통해 여러 가지 가능한 결과를 표현한다. 결정론적 모델은 상대적으로 예측 가능한 시스템에 적합하며, 확률적 모델은 환경의 동작에 외란(Disturbance), 불확실성(Uncertainty) 또는 본질적으로 확률적인 상태 전이가 포함되는 경우에 필요하다.

환경 모델은 해석적 모델(Analytical Model), 데이터 기반 모델(Data-Driven Model), 하이브리드 모델(Hybrid Model)로도 분류할 수 있다. 해석적 모델은 수학적 방정식과 확립된 물리적 원리를 활용하여 시스템의 동작을 설명한다. 데이터 기반 모델은 관찰된 경험으로부터 환경의 관계를 직접 학습한다. 하이브리드 모델은 물리적 지식과 학습된 보정값(Learned Correction)을 결합하여 알려진 구조적 특성(Structural Property)을 유지하면서 모델링되지 않은 동역학(Unmodeled Dynamics)과 매개변수 불확실성(Parameter Uncertainty)을 보상할 수 있도록 한다.

환경 모델을 학습하는 과정은 일반적으로 현재 상태, 행동, 다음 상태 및 보상을 포함하는 상태 전이 표본(Transition Sample)을 수집하는 것으로 시작한다. 이러한 표본은 지도학습(Supervised Learning)을 위한 학습 데이터셋(Training Dataset)을 구성한다. 모델은 예측 결과와 관찰 결과 간의 차이를 최소화하도록 최적화된다. 환경의 복잡성에 따라 선형 회귀(Linear Regression), 다항식 근사(Polynomial Approximation), 확률적 모델(Probabilistic Model) 또는 신경망(Neural Network)을 활용하여 상태 전이 동역학(Transition Dynamics)을 표현할 수 있다.

절대적인 다음 상태 대신 상태 변화량(State Difference)을 예측하는 것은 연속 제어 환경(Continuous Control Environment)에서 일반적으로 사용되는 모델링 전략이다. 모델은 현재 상태가 행동에 반응하여 어떻게 변화하는지를 추정하고, 예측된 변화량을 현재 상태에 더한다. 이러한 잔차 예측(Residual Prediction) 접근 방식은 연속적인 상태 간의 상관관계가 강한 경우 학습을 단순화할 수 있지만, 그 효과는 상태 표현(State Representation), 정규화(Normalization) 및 환경 동역학에 따라 달라진다.

모델 W00과 관련된 역진자 환경(InvertedPendulum Environment)은 연속적인 환경 모델링을 위한 기초 벤치마크(Benchmark)를 제공한다. 이 환경의 동역학은 제어된 수평 방향의 힘을 통해 불안정한 진자를 직립 상태로 유지하는 문제를 포함한다. 위치(Position), 속도(Velocity), 각도(Angle) 및 적용된 행동 간의 관계를 학습함으로써 환경 모델은 이후의 시스템 상태를 예측하고 잠재적인 안정화 전략(Stabilization Strategy)의 평가를 지원할 수 있다.

모델 W01과 관련된 하프치타 환경(HalfCheetah Environment)은 관절형 신체 동역학(Articulated Body Dynamics)과 연속적인 이동 운동(Continuous Locomotion)을 포함하는 훨씬 복잡한 모델링 문제를 제시한다. 다수의 관절(Joint), 액추에이터 힘(Actuator Force), 신체 속도(Body Velocity), 지면 상호작용(Ground Interaction)이 미래 상태에 영향을 미친다. 정확한 모델을 학습하기 위해서는 상호 연결된 기계적 구성 요소 간의 비선형 관계(Nonlinear Relationship)를 파악하면서 다양한 운동 조건에서도 충분한 예측 정확도(Prediction Accuracy)를 유지해야 한다.

환경 모델의 품질은 학습 데이터셋의 포괄 범위(Data Coverage)와 다양성(Data Diversity)에 크게 의존한다. 제한된 정책에 따라 수집된 경험은 전체 상태-행동 공간(State-Action Space)의 일부분만을 표현할 수 있다. 결과적으로 모델은 익숙한 운영 영역에서는 정확하게 동작하지만, 익숙하지 않은 조건에서는 신뢰성이 낮은 예측 결과를 생성할 수 있다. 따라서 일반화(Generalization) 능력을 향상시키고 분포 변화(Distribution Shift)를 줄이기 위해서는 탐색(Exploration)과 반복적인 데이터 수집(Iterative Data Collection)이 필수적이다.

단일 단계 예측(Single-Step Prediction)은 환경 모델이 현재 관찰된 상태와 행동으로부터 다음 상태를 얼마나 정확하게 추정할 수 있는지를 평가한다. 낮은 단일 단계 예측 오차(Single-Step Prediction Error)는 바람직하지만, 이것이 반드시 신뢰성 있는 장기 예측(Long-Term Prediction)을 보장하는 것은 아니다. 실제 계획 과정에서 모델은 자신이 예측한 상태를 이후 단계의 입력으로 사용하는 경우가 많으며, 이로 인해 일반적인 지도학습 조건과는 다른 재귀적 과정(Recursive Process)이 형성된다.

다단계 예측(Multi-Step Prediction)은 일련의 미래 행동에 대해 학습된 상태 전이 함수(Transition Function)를 재귀적으로 적용함으로써 환경 모델링을 확장한다. 관찰된 초기 상태(Initial State)에서 시작하여 모델은 다음 상태를 예측하고, 해당 예측 결과를 활용하여 이후의 상태를 추정한다. 이러한 과정은 시뮬레이션 궤적(Simulated Trajectory)을 생성하며, 에이전트가 행동을 실행하기 전에 미래 결과를 탐색하고 누적 보상(Cumulative Reward)을 추정하며 대안 행동 시퀀스(Alternative Action Sequence)를 비교할 수 있도록 한다.

모델 W02를 통해 다루는 누적 오차(Compounding Error)는 초기 예측 과정에서 발생한 부정확성이 이후의 예측 단계로 전파될 때 발생한다. 상대적으로 정확한 단일 단계 모델이라도 예측 지평(Prediction Horizon)이 길어지면 상당한 편차를 생성할 수 있다. 비선형 동역학(Nonlinear Dynamics), 불안정한 운영 조건(Unstable Operating Condition), 초기 상태에 대한 민감도(Initial State Sensitivity)는 이러한 오차의 누적을 가속화하여 시뮬레이션 궤적이 실제 환경의 동작으로부터 크게 벗어나도록 만들 수 있다.

누적 오차를 줄이고 다단계 예측의 신뢰성을 향상시키기 위해 여러 가지 기술을 활용할 수 있다. 다단계 학습 목적 함수(Multi-Step Training Objective)는 즉각적인 상태 전이에만 집중하는 대신 확장된 궤적 전체에서 발생하는 예측 편차에 직접적으로 페널티를 부과한다. 짧은 시뮬레이션 지평(Shorter Simulation Horizon), 실제 관측값을 활용한 주기적 보정(Periodic Correction), 모델 앙상블(Model Ensemble), 불확실성을 고려한 예측(Uncertainty-Aware Prediction)은 부정확한 예측이 이후의 계획 및 정책 최적화(Policy Optimization)에 미치는 영향을 더욱 줄일 수 있다.

따라서 환경 모델 평가(Environment Model Evaluation)는 단일 단계 예측 정확도와 다단계 궤적 일관성(Multi-Step Trajectory Consistency)을 모두 고려해야 한다. 적절한 평가 지표(Evaluation Metric)에는 상태 예측 오차(State Prediction Error), 보상 예측 오차(Reward Prediction Error), 궤적 편차(Trajectory Deviation), 그리고 예측 지평 길이에 따른 예측 오차가 포함된다. 이전에 관찰되지 않은 궤적을 대상으로 시험하고 예측 결과를 실제 환경의 반응과 비교하는 과정은 모델의 한계, 일반화 실패(Generalization Failure), 신뢰성이 낮은 운영 영역을 식별하는 데 도움이 된다.

로봇공학(Robotics)과 자율 시스템(Autonomous System)에서 신뢰성 있는 환경 모델링은 운동 예측(Motion Prediction), 안정성 분석(Stability Analysis), 에너지 최적화(Energy Optimization), 제약 조건을 고려한 제어(Constraint-Aware Control)를 지원한다. 그러나 물리적 외란(Physical Disturbance), 센서 잡음(Sensor Noise), 액추에이터 지연(Actuator Delay), 마찰 변화(Friction Variation), 적재 하중(Payload)의 변화는 학습된 모델과 실제 시스템 간의 불일치를 발생시킬 수 있다. 변화하는 운영 조건에서도 신뢰성 있는 예측을 유지하기 위해서는 지속적인 모델 검증(Continuous Model Validation)과 통제된 적응(Controlled Adaptation)이 필요하다.

궁극적으로 환경 모델링은 모델 기반 강화학습을 위한 예측 기반(Predictive Foundation)을 확립한다. 역진자(InvertedPendulum)에서 하프치타(HalfCheetah)로의 발전 과정은 환경의 차원(Dimensionality)과 기계적 상호작용(Mechanical Interaction)이 증가함에 따라 모델링의 복잡성이 어떻게 증가하는지를 보여주며, 다단계 예측은 누적된 오차를 관리하는 것이 얼마나 중요한지를 보여준다. 이러한 개념은 모델 예측 제어(Model Predictive Control, MPC), 다이나 프레임워크(Dyna Framework), 고급 월드 모델(Advanced World Model)을 이해하고 발전시키기 위한 필수적인 기반을 제공한다.

## 07.02 Planning with Models MPC [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

Model Predictive Control (MPC) is a planning and control methodology that utilizes an explicit environment model to predict future system behavior and optimize actions over a finite time horizon. Within Model-Based Reinforcement Learning, MPC enables an agent to evaluate alternative action sequences before interacting with the actual environment. This predictive capability supports adaptive decision-making, efficient exploration, and constraint-aware control.

Unlike conventional Model-Free Reinforcement Learning, which typically selects actions according to a learned policy or value function, MPC performs online optimization using a predictive model. At each decision step, the controller observes the current state, generates candidate action sequences, predicts their consequences, and evaluates their expected performance. The action associated with the most promising sequence is selected for execution.

The fundamental principle of MPC is known as receding horizon control. Rather than executing an entire optimized action sequence, the controller applies only its first action and observes the resulting environmental state. The planning horizon then advances by one time step, and the optimization process is repeated. This continuous replanning mechanism enables the controller to respond to disturbances, modeling inaccuracies, and unexpected environmental changes.

An MPC system generally consists of an environment model, a prediction horizon, an objective function, an optimization algorithm, and a feedback mechanism. The environment model estimates future states, while the objective function evaluates predicted trajectories according to desired performance criteria. The optimization algorithm searches for suitable action sequences, and the feedback mechanism incorporates actual observations into subsequent planning operations.

The prediction horizon determines how many future time steps the controller considers during optimization. A short horizon reduces computational requirements and limits the accumulation of model prediction errors but may overlook important long-term consequences. A longer horizon enables more comprehensive planning but increases computational complexity and sensitivity to model inaccuracies. Selecting an appropriate horizon is therefore a critical engineering decision.

The objective function defines the desired behavior of the controlled system. In reinforcement learning applications, MPC commonly maximizes predicted cumulative rewards or minimizes an equivalent cumulative cost. Additional terms may represent energy consumption, tracking errors, control smoothness, mechanical stress, or safety-related penalties. Terminal rewards or costs can also approximate consequences extending beyond the finite prediction horizon.

Candidate action sequences can be optimized through several computational strategies. Exhaustive search may be feasible for small discrete action spaces and short planning horizons, while random shooting evaluates sampled action sequences without requiring differentiable dynamics. More advanced approaches, such as the Cross-Entropy Method, iteratively refine sampling distributions to concentrate computational resources on increasingly promising candidate trajectories.

Gradient-based optimization provides another approach when environment dynamics and objective functions are sufficiently differentiable. By calculating how changes in candidate actions influence predicted outcomes, the controller can iteratively improve action sequences. However, nonlinear dynamics, discontinuities, and complex constraints may introduce local optima or numerical instability, making optimization strategy selection dependent on environmental characteristics.

The CartPole environment, included in the W03 implementation, provides an accessible benchmark for understanding model-based planning with discrete actions. The controller predicts how alternative horizontal forces affect cart position, cart velocity, pole angle, and angular velocity. By evaluating candidate action sequences over a finite horizon, MPC can identify actions that maintain pole stability while preventing the cart from exceeding operational boundaries.

The HalfCheetah environment, also associated with model W03, extends MPC to high-dimensional continuous control. The controller must optimize coordinated actuator commands across multiple joints to generate efficient forward locomotion. Because the number of possible action sequences increases rapidly with action dimensionality and planning horizon, sampling-based optimization becomes particularly useful for managing computational complexity.

The effectiveness of MPC depends strongly on the accuracy of the environment model. Prediction errors can accumulate across successive simulated states, causing optimized trajectories to differ from actual outcomes. Receding horizon control partially mitigates this problem by repeatedly incorporating real observations. Nevertheless, unreliable models can still produce poor decisions, particularly when candidate actions explore unfamiliar regions of the state-action space.

Uncertainty-aware MPC improves planning reliability by considering the limitations of predicted environmental behavior. Probabilistic dynamics models or model ensembles can estimate uncertainty across candidate trajectories. The controller may penalize uncertain outcomes, optimize performance under multiple plausible predictions, or enforce conservative operating constraints. These mechanisms reduce excessive dependence on optimistic predictions from imperfect environment models.

An important advantage of MPC is its ability to incorporate explicit constraints into the planning process. Physical systems frequently impose restrictions on actuator forces, velocities, acceleration, operating temperatures, collision distances, and available energy. By including these restrictions in trajectory optimization, MPC can generate feasible control actions. However, reliable constraint satisfaction requires adequate model accuracy and appropriate treatment of uncertainty.

MPC can also be integrated with reinforcement learning to form hybrid learning and planning architectures. A learned environment model supplies predictive dynamics, while a learned value function estimates long-term returns beyond the planning horizon. A learned policy may generate initial action sequences or guide candidate sampling. Such combinations can improve sample efficiency and reduce online optimization costs while retaining the benefits of predictive decision-making.

Practical MPC deployment requires balancing prediction accuracy, planning quality, and real-time computational constraints. Increasing the number of candidate trajectories or extending the prediction horizon may improve optimization results but also increases decision latency. Parallel trajectory evaluation, warm-start initialization, adaptive planning horizons, and computationally efficient environment models can support timely control decisions on resource-constrained platforms.

In robotics and autonomous systems, MPC provides a powerful foundation for trajectory tracking, obstacle avoidance, locomotion, manipulation, and energy-aware operation. Its ability to evaluate future consequences before physical execution connects environment modeling with practical control engineering. The W03 experiments using CartPole and HalfCheetah illustrate how predictive planning extends from simple discrete control to complex continuous robotic dynamics.

모델 예측 제어(Model Predictive Control, MPC)는 명시적인 환경 모델(Environment Model)을 활용하여 미래 시스템의 동작을 예측하고 유한한 시간 지평(Time Horizon)에 걸쳐 행동을 최적화하는 계획 및 제어 방법론이다. 모델 기반 강화학습(Model-Based Reinforcement Learning)에서 MPC는 에이전트(Agent)가 실제 환경과 상호작용하기 전에 대안 행동 시퀀스(Alternative Action Sequence)를 평가할 수 있도록 한다. 이러한 예측 능력은 적응형 의사결정(Adaptive Decision-Making), 효율적인 탐색(Efficient Exploration), 제약 조건을 고려한 제어(Constraint-Aware Control)를 지원한다.

일반적으로 학습된 정책(Policy) 또는 가치 함수(Value Function)에 따라 행동을 선택하는 기존의 모델 프리 강화학습(Model-Free Reinforcement Learning)과 달리, MPC는 예측 모델(Predictive Model)을 활용하여 온라인 최적화(Online Optimization)를 수행한다. 각 의사결정 단계에서 제어기(Controller)는 현재 상태를 관찰하고, 후보 행동 시퀀스(Candidate Action Sequence)를 생성하며, 그 결과를 예측하고 기대 성능(Expected Performance)을 평가한다. 가장 유망한 시퀀스와 관련된 행동이 실제 실행을 위해 선택된다.

MPC의 기본 원리는 이동 지평 제어(Receding Horizon Control)라고 알려져 있다. 제어기는 최적화된 전체 행동 시퀀스를 실행하는 대신 첫 번째 행동만 적용하고 그 결과로 나타나는 환경 상태를 관찰한다. 이후 계획 지평(Planning Horizon)을 한 시간 단계(Time Step)만큼 이동시키고 최적화 과정을 반복한다. 이러한 지속적인 재계획 메커니즘(Continuous Replanning Mechanism)은 제어기가 외란(Disturbance), 모델링 부정확성(Modeling Inaccuracy), 예상하지 못한 환경 변화에 대응할 수 있도록 한다.

MPC 시스템은 일반적으로 환경 모델(Environment Model), 예측 지평(Prediction Horizon), 목적 함수(Objective Function), 최적화 알고리즘(Optimization Algorithm), 피드백 메커니즘(Feedback Mechanism)으로 구성된다. 환경 모델은 미래 상태를 추정하고, 목적 함수는 원하는 성능 기준(Performance Criteria)에 따라 예측된 궤적을 평가한다. 최적화 알고리즘은 적절한 행동 시퀀스를 탐색하며, 피드백 메커니즘은 실제 관측값(Observation)을 이후의 계획 연산(Planning Operation)에 반영한다.

예측 지평은 제어기가 최적화 과정에서 고려하는 미래 시간 단계의 수를 결정한다. 짧은 지평(Short Horizon)은 계산 요구사항(Computational Requirement)을 줄이고 모델 예측 오차의 누적을 제한하지만, 중요한 장기적 결과를 간과할 수 있다. 긴 지평(Long Horizon)은 더욱 포괄적인 계획을 가능하게 하지만 계산 복잡성(Computational Complexity)과 모델 부정확성에 대한 민감도를 증가시킨다. 따라서 적절한 예측 지평을 선택하는 것은 매우 중요한 공학적 의사결정(Engineering Decision)이다.

목적 함수(Objective Function)는 제어 대상 시스템의 바람직한 동작을 정의한다. 강화학습 응용 분야에서 MPC는 일반적으로 예측된 누적 보상(Predicted Cumulative Reward)을 최대화하거나 이에 상응하는 누적 비용(Cumulative Cost)을 최소화한다. 추가적인 항목은 에너지 소비(Energy Consumption), 추종 오차(Tracking Error), 제어 평활성(Control Smoothness), 기계적 응력(Mechanical Stress), 안전 관련 페널티(Safety-Related Penalty)를 표현할 수 있다. 종단 보상(Terminal Reward) 또는 종단 비용(Terminal Cost)은 유한한 예측 지평을 넘어서는 결과를 근사하는 데에도 활용될 수 있다.

후보 행동 시퀀스는 여러 가지 계산 전략(Computational Strategy)을 통해 최적화할 수 있다. 전수 탐색(Exhaustive Search)은 작은 이산 행동 공간(Discrete Action Space)과 짧은 계획 지평에서 실행 가능할 수 있으며, 무작위 슈팅(Random Shooting)은 미분 가능한 동역학(Differentiable Dynamics)을 요구하지 않고 표본화된 행동 시퀀스를 평가한다. 교차 엔트로피 방법(Cross-Entropy Method, CEM)과 같은 더욱 발전된 접근 방식은 표본 추출 분포(Sampling Distribution)를 반복적으로 개선하여 점차 유망해지는 후보 궤적에 계산 자원을 집중시킨다.

경사 기반 최적화(Gradient-Based Optimization)는 환경 동역학과 목적 함수가 충분히 미분 가능한 경우에 사용할 수 있는 또 다른 접근 방식이다. 후보 행동의 변화가 예측 결과에 어떠한 영향을 미치는지를 계산함으로써 제어기는 행동 시퀀스를 반복적으로 개선할 수 있다. 그러나 비선형 동역학(Nonlinear Dynamics), 불연속성(Discontinuity), 복잡한 제약 조건은 국소 최적해(Local Optimum) 또는 수치적 불안정성(Numerical Instability)을 발생시킬 수 있으므로 최적화 전략의 선택은 환경의 특성에 따라 달라진다.

W03 구현에 포함된 카트폴 환경(CartPole Environment)은 이산 행동(Discrete Action)을 활용한 모델 기반 계획(Model-Based Planning)을 이해하기 위한 접근성 높은 벤치마크(Benchmark)를 제공한다. 제어기는 서로 다른 수평 방향의 힘이 카트 위치(Cart Position), 카트 속도(Cart Velocity), 막대 각도(Pole Angle), 각속도(Angular Velocity)에 어떠한 영향을 미치는지를 예측한다. 유한한 지평에 걸쳐 후보 행동 시퀀스를 평가함으로써 MPC는 카트가 운영 경계(Operational Boundary)를 벗어나지 않도록 하면서 막대의 안정성을 유지하는 행동을 식별할 수 있다.

모델 W03과 관련된 하프치타 환경(HalfCheetah Environment)은 MPC를 고차원 연속 제어(High-Dimensional Continuous Control) 문제로 확장한다. 제어기는 효율적인 전진 이동 운동(Forward Locomotion)을 생성하기 위해 여러 관절에 걸쳐 협조적인 액추에이터 명령(Actuator Command)을 최적화해야 한다. 가능한 행동 시퀀스의 수는 행동 차원(Action Dimensionality)과 계획 지평이 증가함에 따라 급격하게 증가하므로, 표본 기반 최적화(Sampling-Based Optimization)는 계산 복잡성을 관리하는 데 특히 유용하다.

MPC의 효과는 환경 모델의 정확도(Model Accuracy)에 크게 의존한다. 예측 오차(Prediction Error)는 연속적인 시뮬레이션 상태에 걸쳐 누적될 수 있으며, 이로 인해 최적화된 궤적이 실제 결과와 달라질 수 있다. 이동 지평 제어는 실제 관측값을 반복적으로 반영함으로써 이러한 문제를 부분적으로 완화한다. 그럼에도 불구하고 신뢰성이 낮은 모델은 여전히 잘못된 의사결정을 생성할 수 있으며, 특히 후보 행동이 익숙하지 않은 상태-행동 공간(State-Action Space)의 영역을 탐색하는 경우 이러한 문제가 더욱 두드러질 수 있다.

불확실성을 고려한 MPC(Uncertainty-Aware MPC)는 예측된 환경 동작의 한계를 고려함으로써 계획의 신뢰성(Planning Reliability)을 향상시킨다. 확률적 동역학 모델(Probabilistic Dynamics Model) 또는 모델 앙상블(Model Ensemble)은 후보 궤적 전반에 걸친 불확실성을 추정할 수 있다. 제어기는 불확실한 결과에 페널티를 부과하거나, 여러 가지 가능한 예측 결과를 고려하여 성능을 최적화하거나, 보수적인 운영 제약 조건(Conservative Operational Constraint)을 적용할 수 있다. 이러한 메커니즘은 불완전한 환경 모델이 생성하는 낙관적인 예측에 대한 과도한 의존성을 줄여준다.

MPC의 중요한 장점 중 하나는 명시적인 제약 조건(Explicit Constraint)을 계획 과정에 통합할 수 있다는 것이다. 물리적 시스템에는 액추에이터 힘(Actuator Force), 속도(Velocity), 가속도(Acceleration), 작동 온도(Operating Temperature), 충돌 방지 거리(Collision Distance), 가용 에너지(Available Energy) 등에 대한 제한이 존재하는 경우가 많다. 이러한 제한 사항을 궤적 최적화(Trajectory Optimization)에 포함함으로써 MPC는 실행 가능한 제어 행동(Feasible Control Action)을 생성할 수 있다. 그러나 신뢰성 있는 제약 조건 충족(Constraint Satisfaction)을 위해서는 충분한 모델 정확도와 불확실성에 대한 적절한 처리가 필요하다.

MPC는 강화학습과 통합되어 하이브리드 학습 및 계획 아키텍처(Hybrid Learning and Planning Architecture)를 구성할 수도 있다. 학습된 환경 모델은 예측 동역학(Predictive Dynamics)을 제공하고, 학습된 가치 함수(Learned Value Function)는 계획 지평을 넘어서는 장기 반환값(Long-Term Return)을 추정한다. 학습된 정책(Learned Policy)은 초기 행동 시퀀스를 생성하거나 후보 표본 추출(Candidate Sampling)을 유도할 수 있다. 이러한 결합은 예측 기반 의사결정의 장점을 유지하면서 표본 효율성(Sample Efficiency)을 향상시키고 온라인 최적화 비용(Online Optimization Cost)을 줄일 수 있다.

실제 MPC 배포(Practical MPC Deployment)를 위해서는 예측 정확도(Prediction Accuracy), 계획 품질(Planning Quality), 실시간 계산 제약 조건(Real-Time Computational Constraint) 간의 균형을 유지해야 한다. 후보 궤적의 수를 증가시키거나 예측 지평을 확장하면 최적화 결과가 개선될 수 있지만, 의사결정 지연 시간(Decision Latency)도 증가한다. 병렬 궤적 평가(Parallel Trajectory Evaluation), 웜 스타트 초기화(Warm-Start Initialization), 적응형 계획 지평(Adaptive Planning Horizon), 계산 효율적인 환경 모델(Computationally Efficient Environment Model)은 자원이 제한된 플랫폼(Resource-Constrained Platform)에서 적시에 제어 결정을 수행할 수 있도록 지원한다.

로봇공학(Robotics)과 자율 시스템(Autonomous System)에서 MPC는 궤적 추종(Trajectory Tracking), 장애물 회피(Obstacle Avoidance), 이동 운동(Locomotion), 물체 조작(Manipulation), 에너지를 고려한 운영(Energy-Aware Operation)을 위한 강력한 기반을 제공한다. 물리적 실행 이전에 미래 결과를 평가할 수 있는 능력은 환경 모델링(Environment Modeling)과 실제 제어 공학(Control Engineering)을 연결한다. 카트폴(CartPole)과 하프치타(HalfCheetah)를 활용하는 W03 실험은 예측 기반 계획(Predictive Planning)이 단순한 이산 제어(Discrete Control)에서 복잡한 연속 로봇 동역학(Continuous Robotic Dynamics)으로 어떻게 확장되는지를 보여준다.

## 07.03 Dyna Framework Revisited [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

The Dyna framework represents a fundamental architecture that integrates direct reinforcement learning, environment modeling, and planning within a unified decision-making system. Originally introduced as a bridge between Model-Free and Model-Based Reinforcement Learning, Dyna demonstrates how an agent can improve its policy through both actual environmental interactions and simulated experiences generated by an internal predictive model.

The central principle of Dyna is that learning and planning can share a common value update mechanism. Direct reinforcement learning improves value estimates using observed transitions, while planning improves the same estimates using model-generated transitions. From the perspective of the value update algorithm, both experiences provide state, action, reward, and next-state information, although their origins and reliability may differ significantly.

A typical Dyna architecture contains three interconnected processes: direct reinforcement learning, environment-model learning, and model-based planning. Direct learning extracts knowledge from actual interactions, model learning constructs a representation of environmental dynamics, and planning generates hypothetical transitions. These processes operate repeatedly, allowing the agent to improve its predictive capabilities and decision-making performance simultaneously.

Dyna-Q, associated with model D11 and previously introduced in Section 05_07, provides a classical implementation of this integrated architecture. After executing an action and observing its consequences, the agent performs a conventional Q-Learning update and records the transition in its environment model. It subsequently samples previously experienced state-action pairs and performs additional Q-value updates using simulated rewards and next states.

The environment model used in classical Dyna-Q is commonly represented as a tabular structure containing observed state-action transitions. In deterministic environments, storing the most recently observed reward and next state may provide a sufficient representation. Stochastic environments require more comprehensive models that estimate transition probabilities and reward distributions, enabling simulated experiences to reflect the variability of actual environmental behavior.

The number of planning updates performed after each real interaction is an important configuration parameter in Dyna-Q. When no planning updates are performed, the algorithm reduces to conventional Q-Learning. Increasing the number of simulated updates allows information obtained from actual experiences to propagate more rapidly throughout the value function. However, additional planning also increases computational requirements and dependence on model accuracy.

One of the principal advantages of the Dyna framework is improved sample efficiency. A single real interaction can provide information for both direct learning and numerous subsequent planning operations. This capability is particularly valuable when environmental interactions are expensive, slow, or operationally constrained. Nevertheless, simulated experiences cannot independently provide reliable knowledge about environmental regions that the model has never adequately observed.

Dyna-Q also illustrates the importance of balancing learning and planning under imperfect environmental knowledge. When the learned model contains inaccurate transitions or outdated rewards, simulated updates may introduce systematic errors into the value function. Excessive reliance on such predictions can reinforce inappropriate policies. Maintaining an accurate environment model and continuing real-world exploration are therefore essential for reliable policy improvement.

Dyna-Q+, associated with model D12, extends the original architecture by addressing exploration in changing environments. Standard Dyna-Q may continue exploiting previously successful behaviors without discovering newly available opportunities. Dyna-Q+ introduces an exploration bonus during planning that increases with the elapsed time since a state-action pair was last experienced, encouraging the agent to reconsider neglected actions and potentially outdated environmental assumptions.

The exploration mechanism of Dyna-Q+ is particularly useful in nonstationary environments where transition dynamics or reward structures change over time. For example, an initially blocked route may become accessible, or a previously efficient path may become unavailable. By encouraging periodic reconsideration of actions, Dyna-Q+ improves the probability of discovering environmental changes and adapting its policy rather than indefinitely relying on historical experience.

Prioritized Sweeping, associated with model D13, improves planning efficiency by allocating computational resources according to the expected significance of value updates. Instead of selecting previously experienced transitions uniformly at random, the algorithm prioritizes state-action pairs with large estimated Bellman errors. A priority queue organizes pending updates, enabling important changes in value estimates to propagate more efficiently through relevant portions of the environment.

Prioritized Sweeping typically maintains information about predecessor states and actions that can lead to a particular state. When a significant value change occurs, the algorithm identifies predecessor transitions that may require corresponding updates. This backward propagation mechanism concentrates planning on influential dependencies rather than repeatedly processing transitions with negligible errors, improving computational efficiency in environments with structured connectivity.

The differences among Dyna-Q, Dyna-Q+, and Prioritized Sweeping reflect complementary strategies for organizing model-based planning. Dyna-Q emphasizes the integration of actual and simulated experience, Dyna-Q+ emphasizes exploration and adaptation to environmental changes, and Prioritized Sweeping emphasizes computational prioritization. Their relative effectiveness depends on model reliability, environmental stationarity, exploration requirements, and available planning resources.

Revisiting Dyna from the perspective of Model-Based Reinforcement Learning reveals its relationship to Model Predictive Control and modern World Models. While MPC typically evaluates future action sequences to select immediate control actions, classical Dyna uses simulated transitions primarily to improve a persistent value function or policy. Both approaches exploit predictive environmental knowledge but differ in how planning results influence subsequent decisions.

Extending the Dyna architecture to continuous or high-dimensional environments requires replacing tabular models and value functions with suitable function approximators. Learned dynamics models can generate synthetic transitions, while approximate value functions or policies can incorporate these experiences into training. However, model bias, compounding prediction errors, and distribution shifts require careful management through uncertainty estimation, limited rollout horizons, and continued interaction.

In robotics and autonomous systems, the Dyna framework provides a conceptual foundation for combining physical experience, simulation, predictive modeling, and adaptive policy improvement. Real interactions can update both environmental knowledge and control behavior, while simulated experiences accelerate learning without equivalent physical experimentation. The progression from Dyna-Q through Dyna-Q+ and Prioritized Sweeping establishes a bridge toward advanced model-based learning architectures.

다이나 프레임워크(Dyna Framework)는 직접 강화학습(Direct Reinforcement Learning), 환경 모델링(Environment Modeling), 계획(Planning)을 하나의 통합 의사결정 시스템(Unified Decision-Making System)으로 결합하는 기본적인 아키텍처이다. 모델 프리 강화학습(Model-Free Reinforcement Learning)과 모델 기반 강화학습(Model-Based Reinforcement Learning)을 연결하기 위해 처음 제안된 Dyna는 에이전트(Agent)가 실제 환경과의 상호작용뿐만 아니라 내부 예측 모델(Internal Predictive Model)을 통해 생성된 시뮬레이션 경험(Simulated Experience)을 활용하여 정책을 개선할 수 있음을 보여준다.

Dyna의 핵심 원리는 학습(Learning)과 계획(Planning)이 공통의 가치 갱신 메커니즘(Value Update Mechanism)을 공유할 수 있다는 것이다. 직접 강화학습은 관찰된 상태 전이(Observed Transition)를 활용하여 가치 추정값(Value Estimate)을 개선하는 반면, 계획은 모델이 생성한 상태 전이(Model-Generated Transition)를 활용하여 동일한 추정값을 개선한다. 가치 갱신 알고리즘의 관점에서 두 경험은 모두 상태(State), 행동(Action), 보상(Reward), 다음 상태(Next State)에 대한 정보를 제공하지만, 그 출처와 신뢰성에는 상당한 차이가 있을 수 있다.

일반적인 다이나 아키텍처(Dyna Architecture)는 직접 강화학습(Direct Reinforcement Learning), 환경 모델 학습(Environment-Model Learning), 모델 기반 계획(Model-Based Planning)이라는 세 가지 상호 연결된 과정으로 구성된다. 직접 학습은 실제 상호작용으로부터 지식을 추출하고, 모델 학습은 환경 동역학(Environmental Dynamics)에 대한 표현을 구축하며, 계획은 가상 상태 전이(Hypothetical Transition)를 생성한다. 이러한 과정은 반복적으로 수행되며, 에이전트가 예측 능력(Predictive Capability)과 의사결정 성능(Decision-Making Performance)을 동시에 향상시킬 수 있도록 한다.

모델 D11과 관련되며 앞서 05_07절에서 소개된 Dyna-Q는 이러한 통합 아키텍처의 고전적인 구현 방법을 제공한다. 에이전트는 행동을 실행하고 그 결과를 관찰한 이후 일반적인 Q-학습(Q-Learning) 갱신을 수행하고 해당 상태 전이를 환경 모델에 기록한다. 이후 이전에 경험한 상태-행동 쌍(State-Action Pair)을 표본 추출하고, 시뮬레이션된 보상과 다음 상태를 활용하여 추가적인 Q-가치 갱신(Q-Value Update)을 수행한다.

고전적인 Dyna-Q에서 사용되는 환경 모델은 일반적으로 관찰된 상태-행동 전이(State-Action Transition)를 포함하는 테이블 구조(Tabular Structure)로 표현된다. 결정론적 환경(Deterministic Environment)에서는 가장 최근에 관찰된 보상과 다음 상태를 저장하는 것만으로도 충분한 표현이 가능할 수 있다. 확률적 환경(Stochastic Environment)에서는 상태 전이 확률(Transition Probability)과 보상 분포(Reward Distribution)를 추정하는 더욱 포괄적인 모델이 필요하며, 이를 통해 시뮬레이션 경험이 실제 환경 동작의 변동성(Variability)을 반영할 수 있다.

각각의 실제 상호작용 이후 수행되는 계획 갱신(Planning Update)의 횟수는 Dyna-Q의 중요한 구성 매개변수(Configuration Parameter)이다. 계획 갱신을 수행하지 않는 경우 알고리즘은 일반적인 Q-학습과 동일해진다. 시뮬레이션 갱신 횟수를 증가시키면 실제 경험으로부터 획득한 정보가 가치 함수(Value Function) 전체에 더욱 빠르게 전파될 수 있다. 그러나 추가적인 계획은 계산 요구사항(Computational Requirement)과 모델 정확도(Model Accuracy)에 대한 의존성도 증가시킨다.

다이나 프레임워크의 주요 장점 중 하나는 향상된 표본 효율성(Sample Efficiency)이다. 단 한 번의 실제 상호작용도 직접 학습과 이후의 다수 계획 연산(Planning Operation)을 위한 정보를 제공할 수 있다. 이러한 능력은 환경과의 상호작용에 많은 비용이 발생하거나, 시간이 오래 걸리거나, 운영상의 제약이 존재하는 경우에 특히 중요하다. 그럼에도 불구하고 시뮬레이션 경험만으로는 모델이 충분히 관찰한 적이 없는 환경 영역에 대한 신뢰성 있는 지식을 독립적으로 제공할 수 없다.

Dyna-Q는 불완전한 환경 지식(Environmental Knowledge)하에서 학습과 계획 간의 균형을 유지하는 것이 얼마나 중요한지도 보여준다. 학습된 모델에 부정확한 상태 전이 또는 오래된 보상 정보가 포함되어 있으면 시뮬레이션 갱신이 가치 함수에 체계적 오차(Systematic Error)를 발생시킬 수 있다. 이러한 예측에 과도하게 의존하면 부적절한 정책이 강화될 수 있다. 따라서 신뢰성 있는 정책 개선(Policy Improvement)을 위해서는 정확한 환경 모델을 유지하고 실제 환경 탐색(Real-World Exploration)을 지속하는 것이 필수적이다.

모델 D12와 관련된 Dyna-Q+는 변화하는 환경에서의 탐색(Exploration) 문제를 해결함으로써 기존 아키텍처를 확장한다. 표준 Dyna-Q는 새롭게 이용할 수 있는 기회를 발견하지 못한 채 이전에 성공했던 행동을 계속 활용할 수 있다. Dyna-Q+는 특정 상태-행동 쌍을 마지막으로 경험한 이후 경과한 시간에 따라 증가하는 탐색 보너스(Exploration Bonus)를 계획 과정에 도입한다. 이를 통해 에이전트가 오랫동안 선택하지 않은 행동과 잠재적으로 오래된 환경 가정(Environmental Assumption)을 다시 고려하도록 유도한다.

Dyna-Q+의 탐색 메커니즘(Exploration Mechanism)은 상태 전이 동역학(Transition Dynamics)이나 보상 구조(Reward Structure)가 시간에 따라 변화하는 비정상 환경(Nonstationary Environment)에서 특히 유용하다. 예를 들어, 처음에는 차단되어 있던 경로를 이용할 수 있게 되거나 이전에 효율적이었던 경로를 더 이상 이용할 수 없게 될 수 있다. Dyna-Q+는 행동을 주기적으로 재검토하도록 유도함으로써 과거 경험에 무기한 의존하는 대신 환경 변화를 발견하고 정책을 적응시킬 가능성을 높인다.

모델 D13과 관련된 우선순위 스위핑(Prioritized Sweeping)은 가치 갱신의 예상 중요도에 따라 계산 자원(Computational Resource)을 할당함으로써 계획 효율성(Planning Efficiency)을 향상시킨다. 이 알고리즘은 이전에 경험한 상태 전이를 균등하게 무작위 선택하는 대신 추정된 벨만 오차(Bellman Error)가 큰 상태-행동 쌍에 우선순위를 부여한다. 우선순위 큐(Priority Queue)는 대기 중인 갱신을 체계적으로 관리하여 가치 추정값의 중요한 변화가 환경의 관련 영역에 더욱 효율적으로 전파될 수 있도록 한다.

우선순위 스위핑은 일반적으로 특정 상태에 도달할 수 있는 선행 상태(Predecessor State)와 행동에 대한 정보를 유지한다. 상당한 가치 변화(Value Change)가 발생하면 알고리즘은 그에 상응하는 갱신이 필요할 수 있는 선행 상태 전이(Predecessor Transition)를 식별한다. 이러한 역방향 전파 메커니즘(Backward Propagation Mechanism)은 오차가 미미한 상태 전이를 반복적으로 처리하는 대신 영향력이 큰 의존 관계에 계획을 집중시킴으로써 구조화된 연결성(Structured Connectivity)을 가진 환경에서 계산 효율성(Computational Efficiency)을 향상시킨다.

Dyna-Q, Dyna-Q+, 우선순위 스위핑 간의 차이는 모델 기반 계획을 구성하기 위한 상호 보완적인 전략(Complementary Strategy)을 반영한다. Dyna-Q는 실제 경험과 시뮬레이션 경험의 통합을 강조하고, Dyna-Q+는 탐색과 환경 변화에 대한 적응을 강조하며, 우선순위 스위핑은 계산상의 우선순위 설정(Computational Prioritization)을 강조한다. 각각의 상대적인 효과는 모델 신뢰성(Model Reliability), 환경 정상성(Environmental Stationarity), 탐색 요구사항(Exploration Requirement), 가용 계획 자원(Available Planning Resource)에 따라 달라진다.

모델 기반 강화학습의 관점에서 Dyna를 다시 살펴보면 모델 예측 제어(Model Predictive Control, MPC) 및 현대적인 월드 모델(World Model)과의 관계를 이해할 수 있다. MPC는 일반적으로 즉각적인 제어 행동(Immediate Control Action)을 선택하기 위해 미래 행동 시퀀스를 평가하는 반면, 고전적인 Dyna는 지속적으로 유지되는 가치 함수 또는 정책을 개선하기 위해 시뮬레이션 상태 전이를 주로 활용한다. 두 접근 방식 모두 예측적 환경 지식(Predictive Environmental Knowledge)을 활용하지만, 계획 결과가 이후의 의사결정에 영향을 미치는 방식에서는 차이가 있다.

다이나 아키텍처를 연속 환경(Continuous Environment) 또는 고차원 환경(High-Dimensional Environment)으로 확장하려면 테이블 기반 모델과 가치 함수를 적절한 함수 근사기(Function Approximator)로 대체해야 한다. 학습된 동역학 모델(Learned Dynamics Model)은 합성 상태 전이(Synthetic Transition)를 생성할 수 있으며, 근사 가치 함수(Approximate Value Function) 또는 정책은 이러한 경험을 학습 과정에 통합할 수 있다. 그러나 모델 편향(Model Bias), 누적 예측 오차(Compounding Prediction Error), 분포 변화(Distribution Shift)는 불확실성 추정(Uncertainty Estimation), 제한된 롤아웃 지평(Limited Rollout Horizon), 지속적인 상호작용을 통해 신중하게 관리해야 한다.

로봇공학(Robotics)과 자율 시스템(Autonomous System)에서 다이나 프레임워크는 물리적 경험(Physical Experience), 시뮬레이션(Simulation), 예측 모델링(Predictive Modeling), 적응형 정책 개선(Adaptive Policy Improvement)을 결합하기 위한 개념적 기반을 제공한다. 실제 상호작용은 환경에 대한 지식과 제어 행동을 모두 갱신할 수 있으며, 시뮬레이션 경험은 그에 상응하는 양의 물리적 실험 없이도 학습을 가속화할 수 있다. Dyna-Q에서 Dyna-Q+와 우선순위 스위핑으로 이어지는 발전 과정은 고급 모델 기반 학습 아키텍처(Advanced Model-Based Learning Architecture)로 확장하기 위한 연결 고리를 확립한다.

## 07.04 Introduction to World Models

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

World Models represent an important extension of Model-Based Reinforcement Learning in which an agent develops an internal representation of its environment to predict future events, evaluate potential actions, and improve decision-making. Rather than depending exclusively on direct environmental interactions, the agent learns predictive structures that enable it to simulate possible experiences and anticipate the consequences of its behavior.

The concept of a World Model originates from the idea that intelligent behavior requires an understanding of how the surrounding environment evolves. Classical environment models typically describe explicit relationships between states, actions, rewards, and subsequent states. World Models extend this principle by learning internal representations that capture relevant environmental structures, temporal dependencies, and action-dependent dynamics.

A fundamental distinction between conventional environment models and modern World Models concerns the representation of environmental states. Traditional models frequently operate directly within predefined state spaces containing measurable physical variables. Modern World Models may instead learn compact latent representations from high-dimensional observations, including images, sensor measurements, and sequences of environmental interactions.

A typical World Model architecture incorporates an observation encoder, a predictive dynamics model, and task-related prediction components. The encoder transforms raw observations into a latent state, while the dynamics model predicts how this state evolves in response to actions. Additional components may estimate rewards, predict episode termination, or reconstruct observations, depending on the learning objectives and architectural design.

Latent space modeling plays an important role in improving the computational efficiency of World Models. Instead of predicting every detail of a high-dimensional observation, the model learns a compressed representation that preserves information relevant to environmental dynamics and decision-making. An effective latent representation should retain essential relationships while reducing redundant information and unnecessary computational complexity.

Temporal modeling enables World Models to capture relationships across successive observations and actions. In partially observable environments, a single observation may not contain sufficient information to determine the underlying environmental state. Recurrent neural networks, state-space models, and attention-based architectures can integrate historical information to construct internal representations that support more reliable predictions.

Action-conditioned prediction distinguishes World Models used for reinforcement learning from conventional observation forecasting systems. The model must estimate not only how the environment may evolve but also how different actions influence future outcomes. This capability allows the agent to investigate alternative behavioral strategies and compare their predicted consequences before committing to physical or simulated execution.

One of the most important capabilities of World Models is imagination-based learning. Starting from an observed or inferred environmental state, the agent generates hypothetical trajectories by repeatedly applying its learned dynamics model. These imagined experiences can support policy optimization, value estimation, and predictive planning without requiring an equivalent number of interactions with the actual environment.

The relationship between World Models and the Dyna framework illustrates the continuity between classical and modern Model-Based Reinforcement Learning. Both approaches utilize internally generated experiences to improve decision-making. However, whereas classical Dyna commonly employs explicit tabular transition models, modern World Models can generate simulated experiences within learned latent spaces representing complex environments.

World Models also extend the principles of Model Predictive Control by providing learned predictive representations for trajectory optimization. An agent can evaluate candidate action sequences within its internal model and select actions according to expected rewards or operational costs. Planning within a compact latent space may reduce computational requirements compared with repeatedly predicting complete high-dimensional observations.

Training a World Model generally requires collecting sequences of observations, actions, rewards, and subsequent observations. Learning objectives may combine observation reconstruction, latent state prediction, reward prediction, and probabilistic consistency. The relative importance of these objectives depends on whether the model primarily supports environmental understanding, accurate forecasting, or effective reinforcement learning.

Uncertainty estimation is essential because World Models cannot perfectly represent every possible environmental condition. Predictions may become unreliable when the agent encounters unfamiliar states, unexpected disturbances, or previously unobserved actions. Probabilistic dynamics models and model ensembles can help characterize predictive uncertainty, allowing planning algorithms to distinguish reliable predictions from speculative outcomes.

Multi-step prediction and compounding error remain significant challenges in World Model development. Small inaccuracies in predicted latent states can propagate through successive imagination steps, producing trajectories that diverge from actual environmental behavior. Limited imagination horizons, observation-based correction, multi-step training objectives, and uncertainty-aware planning can help reduce the consequences of accumulated errors.

Benchmark environments provide a systematic progression for evaluating World Model capabilities. CartPole offers a relatively simple environment for validating predictive dynamics, while InvertedPendulum and HalfCheetah introduce continuous control and increasingly complex mechanical interactions. Image-based environments such as Breakout extend the challenge to learning predictive representations directly from visual observations.

In robotics and Physical AI, World Models provide a foundation for anticipating motion, predicting physical interactions, evaluating control strategies, and adapting to changing operational conditions. By integrating visual observations, proprioceptive measurements, and action histories, a robot can develop internal predictive representations that support more informed decisions while reducing unnecessary physical experimentation.

World Models therefore establish a conceptual bridge between classical environment modeling and advanced Deep Reinforcement Learning. Their integration of representation learning, predictive dynamics, imagination, and planning extends the foundations established through environment models, MPC, and Dyna. This introductory treatment prepares the theoretical background for the more detailed World Model architectures explored in Volume 30, Chapter 04.

월드 모델(World Model)은 에이전트(Agent)가 미래 사건을 예측하고, 잠재적인 행동을 평가하며, 의사결정을 개선하기 위해 환경에 대한 내부 표현(Internal Representation)을 구축하는 모델 기반 강화학습(Model-Based Reinforcement Learning)의 중요한 확장 개념이다. 에이전트는 직접적인 환경 상호작용에만 의존하는 대신 가능한 경험을 시뮬레이션하고 자신의 행동에 따른 결과를 사전에 예측할 수 있도록 하는 예측 구조(Predictive Structure)를 학습한다.

월드 모델의 개념은 지능적인 행동(Intelligent Behavior)을 위해 주변 환경이 어떻게 변화하는지에 대한 이해가 필요하다는 관점에서 출발한다. 고전적인 환경 모델(Environment Model)은 일반적으로 상태(State), 행동(Action), 보상(Reward), 이후 상태(Subsequent State) 간의 명시적인 관계를 설명한다. 월드 모델은 관련 환경 구조(Environmental Structure), 시간적 의존성(Temporal Dependency), 행동 의존적 동역학(Action-Dependent Dynamics)을 포착하는 내부 표현을 학습함으로써 이러한 원리를 확장한다.

기존의 환경 모델과 현대적인 월드 모델 간의 근본적인 차이점은 환경 상태(Environmental State)의 표현 방식에 있다. 전통적인 모델은 측정 가능한 물리적 변수(Physical Variable)를 포함하는 사전 정의된 상태 공간(Predefined State Space) 내에서 직접 동작하는 경우가 많다. 반면, 현대적인 월드 모델은 이미지(Image), 센서 측정값(Sensor Measurement), 환경 상호작용 시퀀스(Interaction Sequence)를 포함하는 고차원 관측값(High-Dimensional Observation)으로부터 압축된 잠재 표현(Compact Latent Representation)을 학습할 수 있다.

일반적인 월드 모델 아키텍처(World Model Architecture)는 관측 인코더(Observation Encoder), 예측 동역학 모델(Predictive Dynamics Model), 과업 관련 예측 구성 요소(Task-Related Prediction Component)를 포함한다. 인코더는 원시 관측값(Raw Observation)을 잠재 상태(Latent State)로 변환하고, 동역학 모델은 이러한 상태가 행동에 반응하여 어떻게 변화하는지를 예측한다. 추가적인 구성 요소는 학습 목표(Learning Objective)와 아키텍처 설계(Architectural Design)에 따라 보상을 추정하거나, 에피소드 종료(Episode Termination)를 예측하거나, 관측값을 재구성할 수 있다.

잠재 공간 모델링(Latent Space Modeling)은 월드 모델의 계산 효율성(Computational Efficiency)을 향상시키는 데 중요한 역할을 한다. 모델은 고차원 관측값의 모든 세부 사항을 예측하는 대신 환경 동역학과 의사결정에 관련된 정보를 보존하는 압축 표현(Compressed Representation)을 학습한다. 효과적인 잠재 표현은 핵심적인 관계를 유지하면서 중복 정보(Redundant Information)와 불필요한 계산 복잡성(Computational Complexity)을 줄일 수 있어야 한다.

시간적 모델링(Temporal Modeling)은 월드 모델이 연속적인 관측값과 행동 간의 관계를 포착할 수 있도록 한다. 부분 관측 환경(Partially Observable Environment)에서는 단일 관측값만으로 실제 환경의 내부 상태(Underlying Environmental State)를 결정하기에 충분한 정보를 확보하지 못할 수 있다. 순환 신경망(Recurrent Neural Network, RNN), 상태 공간 모델(State-Space Model, SSM), 어텐션 기반 아키텍처(Attention-Based Architecture)는 과거 정보(Historical Information)를 통합하여 더욱 신뢰성 있는 예측을 지원하는 내부 표현을 구축할 수 있다.

행동 조건부 예측(Action-Conditioned Prediction)은 강화학습에 사용되는 월드 모델을 일반적인 관측값 예측 시스템(Observation Forecasting System)과 구별하는 특징이다. 모델은 환경이 어떻게 변화할 것인지를 추정할 뿐만 아니라 서로 다른 행동이 미래 결과에 어떠한 영향을 미치는지도 추정해야 한다. 이러한 능력은 에이전트가 물리적 또는 시뮬레이션 실행을 결정하기 전에 대안 행동 전략(Alternative Behavioral Strategy)을 탐색하고 예측된 결과를 비교할 수 있도록 한다.

월드 모델의 가장 중요한 능력 중 하나는 상상 기반 학습(Imagination-Based Learning)이다. 에이전트는 관찰되거나 추론된 환경 상태에서 시작하여 학습된 동역학 모델(Learned Dynamics Model)을 반복적으로 적용함으로써 가상 궤적(Hypothetical Trajectory)을 생성한다. 이러한 상상 경험(Imagined Experience)은 그에 상응하는 횟수의 실제 환경 상호작용을 요구하지 않으면서 정책 최적화(Policy Optimization), 가치 추정(Value Estimation), 예측 기반 계획(Predictive Planning)을 지원할 수 있다.

월드 모델과 다이나 프레임워크(Dyna Framework) 간의 관계는 고전적인 모델 기반 강화학습과 현대적인 모델 기반 강화학습 사이의 연속성을 보여준다. 두 접근 방식 모두 의사결정을 개선하기 위해 내부적으로 생성된 경험(Internally Generated Experience)을 활용한다. 그러나 고전적인 Dyna가 일반적으로 명시적인 테이블 기반 상태 전이 모델(Tabular Transition Model)을 사용하는 반면, 현대적인 월드 모델은 복잡한 환경을 표현하는 학습된 잠재 공간(Learned Latent Space) 내에서 시뮬레이션 경험을 생성할 수 있다.

월드 모델은 궤적 최적화(Trajectory Optimization)를 위한 학습된 예측 표현(Learned Predictive Representation)을 제공함으로써 모델 예측 제어(Model Predictive Control, MPC)의 원리도 확장한다. 에이전트는 내부 모델 내에서 후보 행동 시퀀스(Candidate Action Sequence)를 평가하고 기대 보상(Expected Reward) 또는 운영 비용(Operational Cost)에 따라 행동을 선택할 수 있다. 압축된 잠재 공간 내에서 계획을 수행하면 완전한 고차원 관측값을 반복적으로 예측하는 방식과 비교하여 계산 요구사항(Computational Requirement)을 줄일 수 있다.

월드 모델의 학습은 일반적으로 관측값, 행동, 보상 및 이후 관측값으로 구성된 시퀀스를 수집하는 과정에서 시작한다. 학습 목적 함수(Learning Objective)는 관측값 재구성(Observation Reconstruction), 잠재 상태 예측(Latent State Prediction), 보상 예측(Reward Prediction), 확률적 일관성(Probabilistic Consistency)을 결합할 수 있다. 이러한 목적 함수의 상대적인 중요도는 모델이 환경 이해(Environmental Understanding), 정확한 미래 예측(Accurate Forecasting), 효과적인 강화학습(Effective Reinforcement Learning) 중 무엇을 주로 지원하는지에 따라 달라진다.

불확실성 추정(Uncertainty Estimation)은 월드 모델이 가능한 모든 환경 조건을 완벽하게 표현할 수 없기 때문에 필수적이다. 에이전트가 익숙하지 않은 상태, 예상하지 못한 외란(Unexpected Disturbance), 이전에 관찰되지 않은 행동을 접하면 예측의 신뢰성이 저하될 수 있다. 확률적 동역학 모델(Probabilistic Dynamics Model)과 모델 앙상블(Model Ensemble)은 예측 불확실성(Predictive Uncertainty)의 특성을 파악하는 데 도움이 되며, 계획 알고리즘(Planning Algorithm)이 신뢰성 있는 예측과 추측에 기반한 결과를 구별할 수 있도록 한다.

다단계 예측(Multi-Step Prediction)과 누적 오차(Compounding Error)는 월드 모델 개발에서 여전히 중요한 과제이다. 예측된 잠재 상태의 작은 부정확성이 연속적인 상상 단계(Imagination Step)를 통해 전파되면서 실제 환경 동작으로부터 벗어나는 궤적을 생성할 수 있다. 제한된 상상 지평(Limited Imagination Horizon), 관측 기반 보정(Observation-Based Correction), 다단계 학습 목적 함수(Multi-Step Training Objective), 불확실성을 고려한 계획(Uncertainty-Aware Planning)은 누적된 오차가 미치는 영향을 줄이는 데 도움이 될 수 있다.

벤치마크 환경(Benchmark Environment)은 월드 모델의 능력을 평가하기 위한 체계적인 단계별 발전 과정을 제공한다. 카트폴(CartPole)은 예측 동역학(Predictive Dynamics)을 검증하기 위한 상대적으로 단순한 환경을 제공하는 반면, 역진자(InvertedPendulum)와 하프치타(HalfCheetah)는 연속 제어(Continuous Control)와 점차 복잡해지는 기계적 상호작용(Mechanical Interaction)을 도입한다. 브레이크아웃(Breakout)과 같은 이미지 기반 환경(Image-Based Environment)은 시각적 관측값(Visual Observation)으로부터 예측 표현을 직접 학습하는 문제로 이러한 도전 과제를 확장한다.

로봇공학(Robotics)과 물리적 인공지능(Physical AI)에서 월드 모델은 운동 예측(Motion Prediction), 물리적 상호작용 예측(Physical Interaction Prediction), 제어 전략 평가(Control Strategy Evaluation), 변화하는 운영 조건에 대한 적응(Adaptation)을 위한 기반을 제공한다. 시각적 관측값, 고유수용성 측정값(Proprioceptive Measurement), 행동 이력(Action History)을 통합함으로써 로봇은 불필요한 물리적 실험(Physical Experimentation)을 줄이면서 더욱 충분한 정보에 기반한 의사결정(Informed Decision-Making)을 지원하는 내부 예측 표현(Internal Predictive Representation)을 구축할 수 있다.

따라서 월드 모델은 고전적인 환경 모델링(Classical Environment Modeling)과 고급 심층 강화학습(Advanced Deep Reinforcement Learning)을 연결하는 개념적 가교(Conceptual Bridge)를 확립한다. 표현 학습(Representation Learning), 예측 동역학(Predictive Dynamics), 상상(Imagination), 계획(Planning)의 통합은 환경 모델, 모델 예측 제어(MPC), 다이나 프레임워크(Dyna Framework)를 통해 확립된 기반을 확장한다. 이러한 입문 내용은 Volume 30의 Chapter 04에서 다루게 될 더욱 상세한 월드 모델 아키텍처(World Model Architecture)를 이해하기 위한 이론적 배경(Theoretical Background)을 마련한다.

## 07.05 Model Based RL in Robotics

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Model-Based Reinforcement Learning provides an important foundation for robotic intelligence by combining predictive environment modeling, sequential decision-making, and adaptive control. Unlike approaches that depend exclusively on repeated physical interactions, model-based methods enable robots to anticipate the consequences of their actions before execution, improving learning efficiency and supporting more informed operational decisions.

Physical robots operate under constraints that distinguish real-world reinforcement learning from purely simulated experiments. Mechanical wear, energy consumption, actuator limitations, environmental uncertainty, and safety requirements restrict the amount of practical experimentation. Model-Based Reinforcement Learning addresses these challenges by utilizing predictive models to generate simulated experiences and evaluate alternative control strategies.

Robotic environment models describe relationships among system states, control actions, external disturbances, and subsequent physical behavior. These models may represent joint positions, velocities, actuator forces, vehicle orientation, contact conditions, and interactions with surrounding objects. Accurate modeling enables robotic systems to predict motion, evaluate stability, and estimate the physical consequences of candidate actions.

Analytical dynamics models are traditionally constructed using established principles of mechanics, kinematics, and control engineering. Such models provide interpretable descriptions of robotic behavior but may struggle to represent complex friction, flexible components, irregular terrain, and uncertain contact dynamics. Data-driven models complement analytical approaches by learning relationships directly from observed robotic experiences.

Hybrid dynamics modeling combines analytical physical models with learned components that compensate for modeling inaccuracies and unknown environmental effects. For example, a mobile robot may utilize established vehicle dynamics equations while learning residual corrections associated with wheel slip and terrain variations. This approach preserves useful physical knowledge while improving predictive accuracy under changing operating conditions.

Model Predictive Control provides a practical mechanism for integrating learned environment models into robotic control systems. The controller predicts future trajectories, evaluates candidate action sequences, and selects actions according to performance objectives and operational constraints. Repeated optimization using updated sensor observations allows the robot to respond to disturbances and changing environmental conditions during execution.

In autonomous mobile robots, Model-Based Reinforcement Learning can support navigation, trajectory tracking, obstacle avoidance, and energy-efficient operation. A predictive model can estimate how steering commands, wheel velocities, and acceleration influence future vehicle positions. By evaluating alternative trajectories before execution, the robot can improve navigation performance while accounting for mobility limitations and environmental constraints.

Outdoor unmanned ground vehicles introduce additional modeling challenges because terrain characteristics directly influence vehicle dynamics. Surface friction, slope, soil deformation, wheel slip, and payload distribution can significantly affect mobility and stability. Learned environment models can complement conventional vehicle dynamics by estimating terrain-dependent responses and supporting adaptive control under uncertain physical conditions.

Robotic manipulation represents another important application of Model-Based Reinforcement Learning. Manipulators must predict how joint movements, applied forces, and contact interactions influence objects within their workspace. Predictive models can support grasp selection, motion planning, assembly operations, and force-sensitive manipulation, particularly when direct experimentation is expensive or risks damaging equipment and materials.

Legged robots require sophisticated predictive models because locomotion involves nonlinear dynamics, intermittent ground contact, balance maintenance, and coordinated actuator control. Model-based methods can evaluate alternative movement strategies and estimate future stability before executing physical actions. Continuous model correction helps compensate for unexpected terrain conditions, external disturbances, and discrepancies between predicted and actual contact behavior.

The Dyna framework provides a conceptual foundation for integrating physical robotic experience with model-generated training data. Actual interactions update both the environment model and the learning algorithm, while simulated transitions provide additional opportunities for policy improvement. This integration can reduce the number of physical experiments required, although simulated experience remains dependent on the accuracy of the learned model.

World Models extend robotic environment modeling by learning internal representations from multimodal observations, including cameras, LiDAR, inertial sensors, joint encoders, and force measurements. These representations can support predictive reasoning within compact latent spaces, allowing robots to evaluate potential future outcomes without reconstructing every environmental detail. Such capabilities connect model-based learning with emerging Physical AI architectures.

Simulation-to-real transfer remains a significant challenge in robotic Model-Based Reinforcement Learning. Models developed within simulated environments may not accurately reproduce physical friction, actuator delays, sensor noise, structural deformation, or environmental disturbances. Domain randomization, system identification, residual dynamics learning, and controlled real-world adaptation can help reduce discrepancies between simulated predictions and actual robotic behavior.

Prediction uncertainty and compounding errors require particular attention when model-based methods are deployed on physical robots. Small inaccuracies may accumulate across successive prediction steps, leading to unreliable trajectories or inappropriate control decisions. Short prediction horizons, model ensembles, continuous sensor feedback, and uncertainty-aware optimization can reduce these risks while supporting more reliable robotic operation.

Practical deployment requires balancing model accuracy, computational efficiency, control frequency, and operational safety. Predictive planning must operate within the timing requirements of embedded controllers and edge computing platforms. Independent safety mechanisms, actuator limits, emergency stopping functions, and fallback controllers remain essential because learned models cannot guarantee safe behavior under every possible environmental condition.

Model-Based Reinforcement Learning ultimately connects environment modeling, predictive planning, simulated experience, and adaptive control within a unified robotic intelligence framework. The principles established through environment modeling, Model Predictive Control, Dyna, and World Models provide a foundation for developing increasingly capable autonomous robots that learn efficiently, anticipate physical consequences, and adapt to complex real-world environments.

모델 기반 강화학습(Model-Based Reinforcement Learning)은 예측적 환경 모델링(Predictive Environment Modeling), 순차적 의사결정(Sequential Decision-Making), 적응형 제어(Adaptive Control)를 결합함으로써 로봇 지능(Robotic Intelligence)을 위한 중요한 기반을 제공한다. 반복적인 물리적 상호작용에만 의존하는 접근 방식과 달리, 모델 기반 방법은 로봇이 행동을 실행하기 전에 그 결과를 예측할 수 있도록 하여 학습 효율성(Learning Efficiency)을 향상시키고 더욱 충분한 정보에 기반한 운영 의사결정(Operational Decision-Making)을 지원한다.

물리적 로봇(Physical Robot)은 실제 환경에서의 강화학습과 순수한 시뮬레이션 실험을 구별하는 다양한 제약 조건하에서 동작한다. 기계적 마모(Mechanical Wear), 에너지 소비(Energy Consumption), 액추에이터 제한(Actuator Limitation), 환경 불확실성(Environmental Uncertainty), 안전 요구사항(Safety Requirement)은 실제로 수행할 수 있는 실험의 양을 제한한다. 모델 기반 강화학습은 예측 모델(Predictive Model)을 활용하여 시뮬레이션 경험(Simulated Experience)을 생성하고 대안 제어 전략(Alternative Control Strategy)을 평가함으로써 이러한 문제를 해결한다.

로봇 환경 모델(Robotic Environment Model)은 시스템 상태(System State), 제어 행동(Control Action), 외부 외란(External Disturbance), 이후의 물리적 동작(Physical Behavior) 간의 관계를 설명한다. 이러한 모델은 관절 위치(Joint Position), 속도(Velocity), 액추에이터 힘(Actuator Force), 차량 자세(Vehicle Orientation), 접촉 조건(Contact Condition), 주변 물체와의 상호작용을 표현할 수 있다. 정확한 모델링은 로봇 시스템이 운동을 예측하고, 안정성(Stability)을 평가하며, 후보 행동(Candidate Action)의 물리적 결과를 추정할 수 있도록 한다.

해석적 동역학 모델(Analytical Dynamics Model)은 전통적으로 역학(Mechanics), 기구학(Kinematics), 제어 공학(Control Engineering)의 확립된 원리를 활용하여 구축된다. 이러한 모델은 로봇 동작에 대한 해석 가능한 설명(Interpretable Description)을 제공하지만, 복잡한 마찰(Friction), 유연한 구성 요소(Flexible Component), 불규칙한 지형(Irregular Terrain), 불확실한 접촉 동역학(Contact Dynamics)을 표현하는 데 어려움을 겪을 수 있다. 데이터 기반 모델(Data-Driven Model)은 관찰된 로봇 경험으로부터 관계를 직접 학습함으로써 해석적 접근 방식을 보완한다.

하이브리드 동역학 모델링(Hybrid Dynamics Modeling)은 해석적 물리 모델(Analytical Physical Model)과 모델링 부정확성(Modeling Inaccuracy) 및 알려지지 않은 환경적 영향을 보상하는 학습된 구성 요소(Learned Component)를 결합한다. 예를 들어, 이동 로봇(Mobile Robot)은 확립된 차량 동역학 방정식(Vehicle Dynamics Equation)을 활용하면서 바퀴 미끄러짐(Wheel Slip)과 지형 변화(Terrain Variation)에 관련된 잔차 보정값(Residual Correction)을 학습할 수 있다. 이러한 접근 방식은 유용한 물리적 지식을 보존하면서 변화하는 운영 조건에서 예측 정확도(Prediction Accuracy)를 향상시킨다.

모델 예측 제어(Model Predictive Control, MPC)는 학습된 환경 모델을 로봇 제어 시스템(Robotic Control System)에 통합하기 위한 실용적인 메커니즘을 제공한다. 제어기(Controller)는 미래 궤적(Future Trajectory)을 예측하고, 후보 행동 시퀀스(Candidate Action Sequence)를 평가하며, 성능 목표(Performance Objective)와 운영 제약 조건(Operational Constraint)에 따라 행동을 선택한다. 갱신된 센서 관측값(Sensor Observation)을 활용한 반복적 최적화(Iterative Optimization)는 로봇이 실행 과정에서 외란과 변화하는 환경 조건에 대응할 수 있도록 한다.

자율 이동 로봇(Autonomous Mobile Robot, AMR)에서 모델 기반 강화학습은 내비게이션(Navigation), 궤적 추종(Trajectory Tracking), 장애물 회피(Obstacle Avoidance), 에너지 효율적 운영(Energy-Efficient Operation)을 지원할 수 있다. 예측 모델은 조향 명령(Steering Command), 바퀴 속도(Wheel Velocity), 가속도(Acceleration)가 미래 차량 위치에 어떠한 영향을 미치는지를 추정할 수 있다. 실행 이전에 대안 궤적(Alternative Trajectory)을 평가함으로써 로봇은 이동성 제한(Mobility Limitation)과 환경 제약 조건(Environmental Constraint)을 고려하면서 내비게이션 성능을 향상시킬 수 있다.

실외 무인 지상 차량(Outdoor Unmanned Ground Vehicle, UGV)은 지형 특성(Terrain Characteristic)이 차량 동역학(Vehicle Dynamics)에 직접적인 영향을 미치기 때문에 추가적인 모델링 과제를 제시한다. 지면 마찰(Surface Friction), 경사도(Slope), 토양 변형(Soil Deformation), 바퀴 미끄러짐(Wheel Slip), 적재 하중 분포(Payload Distribution)는 이동성(Mobility)과 안정성에 상당한 영향을 미칠 수 있다. 학습된 환경 모델은 지형 의존적 반응(Terrain-Dependent Response)을 추정하고 불확실한 물리적 조건에서 적응형 제어를 지원함으로써 기존 차량 동역학 모델을 보완할 수 있다.

로봇 물체 조작(Robotic Manipulation)은 모델 기반 강화학습의 또 다른 중요한 응용 분야이다. 매니퓰레이터(Manipulator)는 관절 운동(Joint Movement), 적용된 힘(Applied Force), 접촉 상호작용(Contact Interaction)이 작업 공간(Workspace) 내의 물체에 어떠한 영향을 미치는지를 예측해야 한다. 예측 모델은 파지 선택(Grasp Selection), 운동 계획(Motion Planning), 조립 작업(Assembly Operation), 힘에 민감한 물체 조작(Force-Sensitive Manipulation)을 지원할 수 있으며, 특히 직접적인 실험에 많은 비용이 발생하거나 장비와 재료가 손상될 위험이 있는 경우에 유용하다.

보행 로봇(Legged Robot)은 이동 운동(Locomotion)에 비선형 동역학(Nonlinear Dynamics), 간헐적 지면 접촉(Intermittent Ground Contact), 균형 유지(Balance Maintenance), 협조적 액추에이터 제어(Coordinated Actuator Control)가 포함되기 때문에 정교한 예측 모델을 필요로 한다. 모델 기반 방법은 물리적 행동을 실행하기 전에 대안 이동 전략(Alternative Movement Strategy)을 평가하고 미래 안정성을 추정할 수 있다. 지속적인 모델 보정(Continuous Model Correction)은 예상하지 못한 지형 조건, 외부 외란, 예측된 접촉 동작과 실제 접촉 동작 간의 불일치를 보상하는 데 도움이 된다.

다이나 프레임워크(Dyna Framework)는 물리적 로봇 경험(Physical Robotic Experience)과 모델 생성 학습 데이터(Model-Generated Training Data)를 통합하기 위한 개념적 기반을 제공한다. 실제 상호작용은 환경 모델과 학습 알고리즘(Learning Algorithm)을 모두 갱신하며, 시뮬레이션 상태 전이(Simulated Transition)는 정책 개선(Policy Improvement)을 위한 추가적인 기회를 제공한다. 이러한 통합은 필요한 물리적 실험의 횟수를 줄일 수 있지만, 시뮬레이션 경험의 신뢰성은 여전히 학습된 모델의 정확도에 의존한다.

월드 모델(World Model)은 카메라(Camera), 라이다(LiDAR), 관성 센서(Inertial Sensor), 관절 인코더(Joint Encoder), 힘 측정값(Force Measurement)을 포함하는 다중 모달 관측값(Multimodal Observation)으로부터 내부 표현(Internal Representation)을 학습함으로써 로봇 환경 모델링을 확장한다. 이러한 표현은 압축된 잠재 공간(Compact Latent Space) 내에서 예측적 추론(Predictive Reasoning)을 지원하여 로봇이 환경의 모든 세부 사항을 재구성하지 않고도 잠재적인 미래 결과를 평가할 수 있도록 한다. 이러한 능력은 모델 기반 학습(Model-Based Learning)과 새롭게 발전하는 물리적 인공지능 아키텍처(Physical AI Architecture)를 연결한다.

시뮬레이션-실제 환경 전이(Simulation-to-Real Transfer, Sim-to-Real)는 로봇 모델 기반 강화학습에서 여전히 중요한 과제이다. 시뮬레이션 환경에서 개발된 모델은 물리적 마찰(Physical Friction), 액추에이터 지연(Actuator Delay), 센서 잡음(Sensor Noise), 구조적 변형(Structural Deformation), 환경 외란(Environmental Disturbance)을 정확하게 재현하지 못할 수 있다. 도메인 무작위화(Domain Randomization), 시스템 식별(System Identification), 잔차 동역학 학습(Residual Dynamics Learning), 통제된 실제 환경 적응(Controlled Real-World Adaptation)은 시뮬레이션 예측과 실제 로봇 동작 간의 불일치를 줄이는 데 도움이 된다.

예측 불확실성(Prediction Uncertainty)과 누적 오차(Compounding Error)는 모델 기반 방법을 물리적 로봇에 배포할 때 특별한 주의가 필요한 요소이다. 작은 부정확성이 연속적인 예측 단계에 걸쳐 누적되면서 신뢰성이 낮은 궤적이나 부적절한 제어 결정(Control Decision)을 발생시킬 수 있다. 짧은 예측 지평(Short Prediction Horizon), 모델 앙상블(Model Ensemble), 지속적인 센서 피드백(Continuous Sensor Feedback), 불확실성을 고려한 최적화(Uncertainty-Aware Optimization)는 더욱 신뢰성 있는 로봇 운영을 지원하면서 이러한 위험을 줄일 수 있다.

실제 배포(Practical Deployment)를 위해서는 모델 정확도(Model Accuracy), 계산 효율성(Computational Efficiency), 제어 주파수(Control Frequency), 운영 안전성(Operational Safety) 간의 균형을 유지해야 한다. 예측 기반 계획(Predictive Planning)은 임베디드 제어기(Embedded Controller)와 엣지 컴퓨팅 플랫폼(Edge Computing Platform)의 시간적 요구사항(Timing Requirement) 내에서 동작해야 한다. 학습된 모델은 가능한 모든 환경 조건에서 안전한 동작을 보장할 수 없으므로 독립적인 안전 메커니즘(Independent Safety Mechanism), 액추에이터 제한(Actuator Limit), 비상 정지 기능(Emergency Stopping Function), 대체 제어기(Fallback Controller)는 여전히 필수적이다.

궁극적으로 모델 기반 강화학습은 환경 모델링(Environment Modeling), 예측 기반 계획(Predictive Planning), 시뮬레이션 경험(Simulated Experience), 적응형 제어(Adaptive Control)를 하나의 통합 로봇 지능 프레임워크(Unified Robotic Intelligence Framework) 내에서 연결한다. 환경 모델링, 모델 예측 제어(Model Predictive Control, MPC), 다이나 프레임워크(Dyna Framework), 월드 모델(World Model)을 통해 확립된 원리는 효율적으로 학습하고, 물리적 결과를 사전에 예측하며, 복잡한 실제 환경에 적응할 수 있는 더욱 발전된 자율 로봇(Autonomous Robot)을 개발하기 위한 기반을 제공한다.
