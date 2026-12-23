**Volume 10. Reinforcement Learning**

# 05. Temporal Difference Learning

## 05.00 TD vs MC vs DP

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

시간차 학습(Temporal Difference Learning, TD), 몬테카를로 방법(Monte Carlo Methods, MC), 동적 계획법(Dynamic Programming, DP)은 강화학습(Reinforcement Learning)에서 가치 추정(Value Estimation)과 정책 개선(Policy Improvement)을 수행하는 세 가지 기본적인 접근 방식이다. 이러한 방법들은 기대 누적 보상(Expected Cumulative Reward)을 최대화한다는 공통된 목표를 가지지만, 환경 모델에 대한 의존성, 경험 샘플링, 갱신 시점 및 계산 요구사항에서 상당한 차이를 보인다.

동적 계획법(Dynamic Programming)은 벨만 방정식(Bellman Equation)을 통해 강화학습의 수학적 기반을 확립한다. 이 방법은 환경의 상태 전이 확률(Transition Probability)과 보상 분포(Reward Distribution)가 알려져 있다고 가정한다. 가능한 상태 전이와 기대 결과를 체계적으로 평가함으로써 반복적인 갱신을 통해 가치 함수(Value Function)를 계산하고, 최적 정책(Optimal Policy)을 도출하기 위한 구조적인 메커니즘을 제공한다.

동적 계획법의 핵심적인 특징은 부트스트래핑(Bootstrapping)으로, 다른 추정값을 이용하여 기존의 가치 추정값을 갱신하는 것을 의미한다. 미래 보상의 전체 시퀀스를 관찰하는 대신, 동적 계획법은 기대 즉시 보상(Expected Immediate Reward)과 할인된 후속 상태 가치(Discounted Successor-State Value)를 계산한다. 이러한 재귀적 관계(Recursive Relationship)는 미래 결과에 관한 정보가 전체 상태 공간을 따라 역방향으로 전파되도록 한다.

동적 계획법은 수학적인 장점에도 불구하고 환경 모델을 확보할 수 없거나 계산 비용이 높은 경우 실질적인 한계에 직면한다. 상태 공간(State Space)과 행동 공간(Action Space)이 커질수록 모든 가능성을 평가하는 전수 평가(Exhaustive Evaluation)가 어려워진다. 자율 시스템(Autonomous System)과 불확실한 환경에서는 정확한 상태 전이 확률을 확보하기 어려울 수 있으며, 이는 경험 기반 학습(Experience-Driven Learning) 방법의 개발을 촉진한다.

몬테카를로 방법(Monte Carlo Methods)은 샘플링된 경험(Sampled Experience)으로부터 가치 함수를 직접 추정함으로써 이러한 한계를 해결한다. 상태 전이 확률에 대한 명시적인 지식을 요구하는 대신, 환경과의 상호작용을 통해 에피소드(Episode)를 생성하고 해당 에피소드에서 획득한 누적 할인 보상(Cumulative Discounted Reward)을 계산한다. 방문한 상태 또는 행동과 관련된 관측 반환값(Observed Return)을 평균화함으로써 가치 추정값을 점진적으로 개선한다.

동적 계획법과 달리 전통적인 몬테카를로 방법은 부트스트래핑(Bootstrapping)을 사용하지 않는다. 학습 목표값(Learning Target)은 기존의 가치 추정값이 아니라 실제로 관찰된 보상만으로 구성된다. 따라서 적절한 샘플링 조건에서는 샘플링된 반환값이 정책 가치(Policy Value)에 대한 불편 추정값(Unbiased Estimate)을 제공한다. 그러나 확률적 상태 전이(Stochastic Transition)와 불확실한 보상으로 인해 개별 반환값은 상당히 높은 분산(Variance)을 나타낼 수 있다.

전통적인 몬테카를로 학습(Monte Carlo Learning)의 중요한 한계는 완료된 에피소드에 의존한다는 점이다. 에이전트(Agent)는 일반적으로 에피소드가 종료될 때까지 전체 반환값(Full Return)을 계산할 수 없다. 이러한 지연 갱신 메커니즘(Delayed Update Mechanism)은 장시간 수행되는 작업, 희소 보상(Sparse Reward) 또는 연속적인 운영(Continuous Operation)이 요구되는 환경에서 학습 효율성을 저하시킬 수 있다. 이러한 환경에서는 의미 있는 종료 조건이 드물거나 존재하지 않을 수 있기 때문이다.

시간차 학습(Temporal Difference Learning)은 몬테카를로 방법의 경험 기반 특성과 동적 계획법의 부트스트래핑 메커니즘을 결합한다. 완전한 환경 모델(Environment Model)을 요구하지 않고 샘플링된 환경 상태 전이로부터 직접 학습한다. 동시에 기존의 가치 추정값을 활용하여 학습 목표값을 구성함으로써 가치 갱신 이전에 전체 에피소드를 관찰해야 하는 요구사항을 제거한다.

단일 단계 시간차 학습(One-Step Temporal Difference Learning)에서 학습 목표값은 즉시 보상(Immediate Reward)과 할인된 다음 상태의 가치 추정값으로 구성된다. 이러한 목표값은 현재 상태의 가치 추정값과 비교된다. 이 과정에서 발생하는 차이를 시간차 오차(Temporal Difference Error, TD Error)라고 하며, 이는 에이전트의 이전 예측과 새롭게 확보된 정보 사이의 불일치를 나타낸다.

시간차 오차(Temporal Difference Error)는 가치 조정의 방향과 크기를 결정하는 기본적인 학습 신호(Learning Signal)를 제공한다. 양의 오차(Positive Error)는 관측된 보상과 예측된 미래 결과가 이전의 기대치를 초과했음을 의미하며, 음의 오차(Negative Error)는 기대보다 불리한 결과가 발생했음을 의미한다. 학습률(Learning Rate)은 각각의 새로운 관측값이 기존의 가치 추정값에 얼마나 강하게 영향을 미치는지를 제어한다.

동적 계획법, 몬테카를로 방법, 시간차 학습의 차이는 각각의 백업 메커니즘(Backup Mechanism)을 통해 이해할 수 있다. 동적 계획법은 가능한 후속 상태와 보상에 대한 기댓값 백업(Expected Backup)을 수행한다. 몬테카를로 방법은 관측된 전체 반환값을 사용하는 샘플 백업(Sampled Backup)을 수행한다. 시간차 학습은 즉각적인 경험과 추정된 이후의 가치를 사용하는 샘플 백업을 수행함으로써 샘플링(Sampling)과 부트스트래핑을 결합한다.

이러한 차이는 중요한 편향-분산 상충관계(Bias-Variance Trade-off)를 발생시킨다. 몬테카를로 목표값은 전체 샘플링 궤적(Sampled Trajectory)에 의존하기 때문에 일반적으로 높은 분산을 가진다. 시간차 학습의 목표값은 후속 상태의 가치 추정값이 부정확할 경우 편향(Bias)을 발생시킬 수 있지만, 일반적으로 더 낮은 분산을 나타낸다. 동적 계획법은 정확한 환경 모델이 제공될 경우 샘플링 분산(Sampling Variance)을 제거할 수 있지만, 중간 단계의 부트스트래핑 추정값은 여전히 부정확할 수 있다.

시간차 학습은 온라인 학습(Online Learning)과 점진적 학습(Incremental Learning)에 특히 적합하다. 각각의 환경 상태 전이는 가치 함수의 갱신에 즉시 기여할 수 있으므로, 에이전트는 환경과 상호작용하는 과정에서 자신의 예측을 지속적으로 개선할 수 있다. 또한 테이블 기반 시간차 예측(Tabular TD Prediction)은 단일 단계 갱신을 위해 전체 과거 궤적(Historical Trajectory)을 저장할 필요가 없으므로 상대적으로 적은 추가 메모리만을 요구한다.

할인율(Discount Factor)은 즉시 보상과 미래 보상(Future Reward)의 상대적인 중요도를 결정함으로써 세 가지 접근 방식 모두에 영향을 미친다. 시간차 학습에서는 후속 상태의 가치 추정값이 학습 목표값에 기여하는 정도도 제어한다. 종료 상태(Terminal State)를 올바르게 처리하는 것은 매우 중요하다. 실제로 종료된 에피소드에는 이후의 반환값이 존재하지 않지만, 시간 제한에 의한 중단(Time-Limit Truncation)의 경우에는 여전히 부트스트래핑이 필요할 수 있기 때문이다.

몬테카를로 방법과 시간차 학습의 관계는 단일 단계 갱신을 넘어 확장된다. N단계 방법(N-Step Methods)은 여러 단계에서 관찰된 보상을 반영한 후, 이후 상태의 가치 추정값을 이용하여 부트스트래핑을 수행한다. 적격성 추적(Eligibility Trace)은 이전에 방문한 상태들에 학습 신호를 분배함으로써 이러한 관계를 더욱 일반화한다. 이를 통해 즉각적인 갱신과 장기적인 기여도 할당(Long-Term Credit Assignment) 사이의 균형을 조절하는 유연한 메커니즘을 제공한다.

시간차 학습은 고전적 강화학습 제어 알고리즘(Classical Reinforcement Learning Control Algorithm)의 기반도 제공한다. SARSA는 경험을 생성하는 정책에 따라 행동 가치(Action Value)를 추정하는 반면, Q-학습(Q-Learning)은 후속 상태에서 추정된 행동 가치 중 최댓값을 학습 목표값으로 사용한다. 기대 SARSA(Expected SARSA)는 샘플링된 후속 행동을 가능한 행동들에 대한 기댓값으로 대체함으로써 학습 목표값의 분산을 제어하는 또 다른 접근 방식을 제공한다.

이러한 방법들의 실질적인 차이는 4×4 및 8×8 격자로 구성된 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)을 통해 분석할 수 있다. 동적 계획법은 알려진 상태 전이 모델(Transition Model)을 이용하여 기준 가치 함수(Reference Value Function)를 확립할 수 있다. 몬테카를로 방법은 완료된 탐색 에피소드로부터 가치를 추정하며, 시간차 학습은 개별 상태 전이가 발생할 때마다 추정값을 갱신한다. 이를 통해 각 방법의 수렴 특성(Convergence Behavior)과 샘플 효율성(Sample Efficiency)을 비교할 수 있다.

궁극적으로 동적 계획법, 몬테카를로 방법, 시간차 학습은 어느 하나가 모든 상황에서 우월한 대안이라기보다 상호 보완적인 해결책(Complementary Solution)을 나타낸다. 각 방법의 적합성은 환경 모델의 가용성(Model Availability), 에피소드의 지속 시간(Episode Duration), 계산 자원(Computational Resource), 환경 상호작용 비용(Interaction Cost)에 따라 달라진다. 특히 시간차 학습은 적응형 의사결정(Adaptive Decision-Making), 다단계 학습(Multi-Step Learning), 그리고 이후의 계획과 경험의 통합(Integration of Planning and Experience)을 위한 중요한 기반을 확립한다.

## 05.01 TD Prediction [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

시간차 예측(Temporal Difference Prediction, TD Prediction)은 환경과의 직접적인 상호작용을 통해 주어진 정책에 대한 가치 함수(Value Function)를 추정하는 강화학습(Reinforcement Learning)의 기본적인 기법이다. 동적 계획법(Dynamic Programming)과 달리 환경의 상태 전이 확률(Transition Probability)에 대한 명시적인 지식을 요구하지 않는다. 또한 몬테카를로 방법(Monte Carlo Methods)과 달리 에피소드가 종료되기 전에 가치 추정값을 갱신할 수 있으므로 개별 상태 전이로부터 점진적 학습(Incremental Learning)을 수행할 수 있다.

시간차 예측의 주요 목적은 에이전트(Agent)가 고정된 정책(Fixed Policy)을 따를 때 각 상태에서 기대되는 누적 할인 보상(Expected Cumulative Discounted Reward)을 추정하는 것이다. 이러한 값은 상태 가치 함수(State-Value Function) Vπ(s)로 표현되며, 여기서 π는 평가 대상 정책을 의미한다. 정확한 가치 추정(Value Estimation)은 에이전트가 현재의 의사결정 전략을 반드시 변경하지 않고도 특정 상태를 방문하는 것에 따른 장기적인 결과를 이해할 수 있도록 한다.

시간차 예측의 가장 단순한 형태는 단일 단계 시간차 학습(One-Step TD Learning)이라고도 불리는 TD(0)이다. 각 시간 단계(Time Step)에서 에이전트는 현재 상태 Sₜ를 관찰하고, 주어진 정책에 따라 행동을 선택하며, 보상 Rₜ₊₁을 획득한 후 다음 상태 Sₜ₊₁로 전이한다. 이러한 관측값은 실제로 관찰된 보상과 기존의 예측값을 결합하여 현재 상태의 가치 추정값을 즉시 갱신하는 데 사용된다.

TD(0)의 기본적인 갱신 규칙(Update Rule)은 V(Sₜ) ← V(Sₜ) + α[Rₜ₊₁ + γV(Sₜ₊₁) − V(Sₜ)]로 표현된다. 여기서 α는 학습률(Learning Rate)을 나타내며, γ는 할인율(Discount Factor)을 의미한다. 대괄호 내부의 표현식은 시간차 오차(Temporal Difference Error)를 정의하며, 현재 가치 추정값과 즉각적인 경험 및 예측된 미래 보상을 기반으로 새롭게 구성된 학습 목표값(Learning Target) 사이의 불일치를 측정한다.

시간차 목표값(TD Target)은 Rₜ₊₁ + γV(Sₜ₊₁)로 정의되며, 즉시 보상(Immediate Reward)과 할인된 후속 상태의 가치 추정값을 결합한 값을 나타낸다. 이러한 목표값은 완전히 관찰된 반환값(Observed Return)이 아니라 기존의 가치 추정값을 포함하므로, 시간차 예측은 부트스트래핑(Bootstrapping)을 활용한다. 이 메커니즘은 미래 보상의 전체 시퀀스(Sequence)를 확보할 때까지 기다리지 않고도 학습을 진행할 수 있도록 한다.

일반적으로 δₜ로 표현되는 시간차 오차(Temporal Difference Error)는 각 상태 전이에서 예측 정확도(Prediction Accuracy)를 정량적으로 측정하는 지표를 제공한다. 양의 시간차 오차(Positive TD Error)는 새롭게 구성된 목표값에 비해 현재 상태의 가치가 과소 추정(Underestimation)되었음을 의미한다. 음의 시간차 오차(Negative TD Error)는 해당 목표값에 비해 가치가 과대 추정(Overestimation)되었음을 나타낸다. 오차가 0에 가까워질수록 현재 예측은 관측된 상태 전이 및 추정된 미래 가치와 더욱 일치하게 된다.

학습률(Learning Rate)은 각각의 시간차 오차가 가치 함수에 얼마나 강하게 영향을 미치는지를 결정한다. 상대적으로 높은 학습률은 빠른 적응(Rapid Adaptation)을 가능하게 하지만, 확률적 환경(Stochastic Environment)에서는 상당한 변동을 발생시킬 수 있다. 낮은 학습률은 일반적으로 더욱 안정적인 갱신을 제공하지만, 정확한 추정값을 확보하기 위해 더 많은 상호작용을 요구한다. 점진적으로 감소하는 학습률은 적절한 수학적 조건에서 정상 환경(Stationary Environment)의 수렴(Convergence)을 지원할 수 있다.

할인율(Discount Factor)은 가치 추정 과정에서 미래 보상(Future Reward)에 부여되는 중요도를 결정한다. 할인율이 0에 가까워지면 시간차 예측은 즉시 보상을 강조한다. 반대로 할인율이 1에 가까워지면 알고리즘은 장기적인 결과에 더 높은 중요도를 부여한다. 적절한 할인율을 선택하기 위해서는 작업 지속 시간(Task Duration), 보상 발생 시점(Reward Timing), 환경 특성(Environmental Characteristics), 그리고 목표로 하는 의사결정 시간 범위(Decision-Making Horizon)를 고려해야 한다.

테이블 기반 시간차 예측(Tabular TD Prediction)에서 가치 함수는 각각의 이산 상태(Discrete State)에 대응하는 하나의 수치 추정값을 포함하는 테이블로 표현된다. 이러한 추정값은 일반적으로 0으로 초기화되지만, 다른 초기화 전략(Initialization Strategy)도 적용할 수 있다. 에이전트가 반복적으로 상태를 방문하고 상태 전이를 관찰함에 따라 해당 테이블의 항목들이 점진적으로 갱신된다. 이러한 표현 방식은 고전적 강화학습(Classical Reinforcement Learning)을 이해하기 위한 명확한 기반을 제공한다.

시간차 예측과 벨만 기댓값 방정식(Bellman Expectation Equation) 사이의 관계는 특히 중요하다. 벨만 방정식(Bellman Equation)은 주어진 정책에서 기대 즉시 보상(Expected Immediate Reward)과 할인된 후속 상태 가치(Discounted Successor-State Value)를 통해 특정 상태의 가치를 표현한다. 시간차 예측은 가능한 모든 환경 결과에 대한 기댓값을 명시적으로 계산하는 대신, 개별적으로 샘플링된 상태 전이(Sampled Transition)를 이용하여 이러한 관계를 근사한다.

몬테카를로 예측(Monte Carlo Prediction)과 비교하면 시간차 예측은 일반적으로 더 빈번한 학습 기회를 제공하며, 학습 목표값의 분산(Target Variance)이 더 낮은 경우가 많다. 그러나 추정된 후속 상태 가치에 의존하기 때문에 일시적인 편향(Temporary Bias)이 발생할 수 있다. 몬테카를로 예측은 완전히 관찰된 반환값을 사용함으로써 이러한 특정 편향의 원인을 제거한다. 두 접근 방식의 상대적인 효과는 환경의 확률적 특성(Environmental Stochasticity), 초기화, 에피소드 길이 및 샘플링 조건에 따라 달라진다.

적절한 조건에서 테이블 기반 TD(0) 예측은 고정된 정책의 실제 가치 함수(True Value Function)로 수렴한다. 이러한 조건에는 일반적으로 유한한 정상 마르코프 의사결정 과정(Finite Stationary Markov Decision Process), 관련 상태에 대한 충분한 방문(Sufficient State Visitation), 그리고 적절한 확률적 근사(Stochastic Approximation) 요구사항을 충족하는 학습률이 포함된다. 고정 학습률(Constant Learning Rate)은 변화하는 환경을 추적하는 데 유용할 수 있지만, 가치 추정값의 지속적인 변동이 발생할 수 있다.

시간차 예측의 실질적인 구현(Practical Implementation)은 4×4 및 8×8 격자 구조로 구성된 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)을 이용하여 개발할 수 있다. 에이전트는 사전에 정의된 정책(Predefined Policy)을 따르면서 상태 전이와 보상을 수집한다. 각각의 상호작용 이후에는 TD(0) 갱신 규칙을 사용하여 해당 상태의 가치 추정값을 갱신한다. 결과적으로 생성된 가치 테이블(Value Table)은 목표 도달에 성공한 상태 전이로부터 기대 미래 보상이 어떻게 역방향으로 전파되는지를 보여준다.

신뢰성 있는 구현을 위해서는 에피소드 종료(Episode Termination)를 올바르게 처리하는 것이 필수적이다. 상태 전이가 실제 종료 상태(Terminal State)에 도달하면 이후의 가치(Continuation Value)는 0으로 처리되며, 즉시 보상이 완전한 시간차 목표값이 된다. 외부 시간 제한으로 인해 에피소드가 중단되는 경우에는 일반적으로 마지막으로 관찰된 상태에서 부트스트래핑을 계속해야 한다. 종료(Termination)와 중단(Truncation)을 혼동하면 학습된 가치 추정값이 체계적으로 왜곡될 수 있다.

시간차 예측의 성능은 학습된 상태 가치와 동적 계획법의 정책 평가(Policy Evaluation)를 통해 획득한 기준 가치(Reference Value)를 비교함으로써 평가할 수 있다. 두 방법은 동일한 환경 조건에서 동일한 정책을 평가해야 한다. 평균 절대 오차(Mean Absolute Error, MAE), 평균 제곱근 오차(Root Mean Squared Error, RMSE), 수렴 속도(Convergence Speed), 샘플링된 상태 전이 횟수(Number of Sampled Transitions)와 같은 지표는 예측 정확도와 학습 효율성(Learning Efficiency)을 평가하는 데 유용한 측정 기준을 제공한다.

시간차 예측은 SARSA, Q-학습(Q-Learning), N단계 방법(N-Step Methods), 적격성 추적(Eligibility Trace)을 포함하는 더욱 발전된 강화학습 알고리즘의 개념적 기반(Conceptual Foundation)을 확립한다. 기본적인 TD(0)는 고정된 정책을 평가하는 데 중점을 두지만, 점진적 갱신 메커니즘(Incremental Update Mechanism)은 행동 가치 추정(Action-Value Estimation)과 정책 개선(Policy Improvement)으로 확장될 수 있다. 이러한 발전 과정은 고전적인 가치 예측(Value Prediction)을 적응형 제어(Adaptive Control), 계획 통합(Planning Integration), 그리고 더욱 정교한 강화학습 시스템(Reinforcement Learning System)으로 연결한다.

## 05.02 SARSA On Policy TD Control [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

SARSA는 가치 예측(Value Prediction)을 순차적 의사결정(Sequential Decision-Making)과 정책 최적화(Policy Optimization)로 확장하는 기본적인 온폴리시 시간차 제어(On-Policy Temporal Difference Control) 알고리즘이다. 고정된 정책을 평가하는 시간차 예측(TD Prediction)과 달리, SARSA는 행동 가치를 추정하는 동시에 경험을 생성하는 정책을 개선한다. 명시적인 환경 모델(Environment Model)을 요구하지 않고 점진적인 환경 상호작용을 통해 에이전트가 효과적인 행동 전략을 발견할 수 있도록 한다.

SARSA라는 명칭은 학습 과정에 포함되는 다섯 가지 요소인 상태(State), 행동(Action), 보상(Reward), 상태(State), 행동(Action)에서 유래한다. 이러한 요소들은 상태 전이 시퀀스(Transition Sequence)인 (Sₜ, Aₜ, Rₜ₊₁, Sₜ₊₁, Aₜ₊₁)에 대응한다. 알고리즘은 현재 상태-행동 쌍(State-Action Pair)과 다음 상태-행동 쌍을 모두 사용하여 학습 목표값(Learning Target)을 구성함으로써 가치 추정과 에이전트가 실제로 수행하는 행동 사이에 직접적인 관계를 형성한다.

SARSA의 주요 목적은 상태 s에서 행동 a를 선택한 후 정책 π를 따를 때 획득할 것으로 기대되는 누적 할인 보상(Expected Cumulative Discounted Reward)을 나타내는 행동 가치 함수(Action-Value Function) Qπ(s, a)를 추정하는 것이다. 상태 가치 함수(State-Value Function)와 달리 행동 가치 함수는 동일한 상태에서 선택할 수 있는 여러 행동의 결과를 명시적으로 구분한다. 이를 통해 에이전트는 추정된 행동 가치를 직접 비교하여 자신의 의사결정을 개선할 수 있다.

SARSA의 기본적인 갱신 규칙(Update Rule)은 Q(Sₜ, Aₜ) ← Q(Sₜ, Aₜ) + α[Rₜ₊₁ + γQ(Sₜ₊₁, Aₜ₊₁) − Q(Sₜ, Aₜ)]로 표현된다. 여기서 α는 학습률(Learning Rate)을 나타내며, γ는 할인율(Discount Factor)을 의미한다. 대괄호 내부의 표현식은 시간차 오차(Temporal Difference Error)를 정의하며, 현재 행동 가치 추정값과 관측된 경험으로부터 새롭게 구성된 학습 목표값 사이의 불일치를 측정한다.

SARSA의 학습 목표값(Learning Target)은 즉시 보상(Immediate Reward)과 현재 정책에 의해 선택된 다음 행동에 해당하는 할인된 행동 가치로 구성된다. 이러한 다음 행동은 반드시 가장 높은 추정 가치를 가진 행동일 필요는 없다. 대신 탐색적 의사결정(Exploratory Decision)을 포함하여 에이전트의 실제 행동 전략(Behavioral Strategy)을 반영한다. 따라서 SARSA는 자신의 탐색 행동(Exploration Behavior)으로 인해 발생하는 결과까지 반영한 행동 가치를 학습한다.

SARSA의 온폴리시(On-Policy) 특성은 Q-학습(Q-Learning)과 같은 오프폴리시 강화학습(Off-Policy Reinforcement Learning) 알고리즘과 구별되는 중요한 특징이다. SARSA에서는 환경 상호작용을 생성하는 행동 정책(Behavior Policy)이 동시에 평가 및 개선의 대상이 되는 정책이다. 이러한 일관성은 미래의 의사결정이 항상 탐욕적(Greedy)일 것이라고 가정하는 대신, 탐색적 행동을 실제로 수행함으로써 발생하는 결과를 알고리즘이 고려할 수 있도록 한다.

탐색(Exploration)과 활용(Exploitation) 사이의 균형은 일반적으로 엡실론 탐욕 정책(Epsilon-Greedy Policy)을 통해 조절된다. 에이전트는 확률 ε로 사용 가능한 행동 공간(Action Space)에서 무작위로 행동을 선택한다. 그 외의 경우에는 가장 높은 추정 Q값(Q-Value)을 가진 행동을 선택한다. 이러한 메커니즘은 에이전트가 축적된 지식을 점진적으로 활용하는 동시에 잠재적으로 유리한 대안을 발견할 수 있도록 하여, 차선의 전략(Suboptimal Strategy)에 너무 일찍 고착되는 위험을 감소시킨다.

학습 과정은 모든 이산 상태-행동 쌍(Discrete State-Action Pair)에 대한 추정값을 포함하는 Q-테이블(Q-Table)을 초기화하는 것부터 시작된다. 각 에피소드(Episode)가 시작될 때 환경을 초기화하고 현재 정책에 따라 최초 행동을 선택한다. 해당 행동을 실행한 후 에이전트는 보상과 후속 상태(Successor State)를 관찰하고, 다음 행동을 선택하며, 해당 Q값을 갱신한다. 이후 에피소드가 종료될 때까지 이러한 상호작용 과정을 지속한다.

시간차 오차(Temporal Difference Error)는 SARSA의 핵심적인 피드백 신호(Feedback Signal)를 제공한다. 양의 오차(Positive Error)는 현재 상태-행동 쌍의 가치 추정값을 증가시키며, 음의 오차(Negative Error)는 해당 추정값을 감소시킨다. 반복적인 갱신은 미래 보상에 관한 정보를 이전에 경험한 상태 전이를 따라 역방향으로 전파한다. 이러한 부트스트래핑(Bootstrapping) 메커니즘은 에이전트가 전체 에피소드의 반환값을 기다리지 않고도 행동 가치 추정값을 개선할 수 있도록 한다.

학습률(Learning Rate)은 개별 Q값 조정의 크기를 제어하며, 할인율(Discount Factor)은 미래 보상의 상대적인 중요도를 결정한다. 지나치게 높은 학습률은 불안정한 추정값을 발생시킬 수 있으며, 지나치게 낮은 학습률은 적응 속도를 저하시킬 수 있다. 탐색 매개변수(Exploration Parameter) 또한 학습 행동에 영향을 미친다. 불충분한 탐색은 상태-행동 공간의 탐색 범위(State-Action Coverage)를 제한하며, 과도한 탐색은 운영 성능(Operational Performance)을 저하시킬 수 있기 때문이다.

SARSA는 적절한 테이블 기반 학습 조건(Tabular Learning Condition)에서 최적 행동 가치 함수(Optimal Action-Value Function)로 수렴할 수 있다. 이러한 조건에는 관련 상태-행동 쌍에 대한 충분한 탐색, 적절하게 감소하는 학습률, 그리고 무한한 탐색을 유지하면서 극한에서 탐욕적으로 변화하는 정책이 포함된다. 이러한 특성은 일반적으로 무한 탐색을 유지하는 극한 탐욕성(Greedy in the Limit with Infinite Exploration, GLIE)이라고 한다. 지속적인 엡실론 탐욕 탐색(Epsilon-Greedy Exploration)은 일반적으로 완전히 탐욕적인 최적 정책으로의 수렴을 보장하지 않는다.

SARSA의 중요한 실질적 특징은 탐색과 관련된 위험(Exploration-Related Risk)을 행동 가치 추정에 반영할 수 있다는 점이다. 위험 구역(Hazardous Region)이 포함된 탐색 환경에서는 의도한 경로가 효율적이더라도 탐색적 행동으로 인해 불리한 결과가 발생할 수 있다. SARSA는 자신의 탐색 정책(Exploratory Policy)에서 더 높은 기대 반환값(Expected Return)을 달성할 수 있는 대체 경로(Alternative Route)를 학습할 수 있다. 그러나 이러한 행동 특성이 형식적인 안전 보장(Formal Safety Guarantee)을 의미하는 것은 아니다.

실질적인 구현(Practical Implementation)에는 4×4 및 8×8 격자 구조로 구성된 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)을 사용할 수 있다. 에이전트는 구멍(Hole)을 회피하면서 초기 위치에서 지정된 목표 지점까지 이동하는 방법을 학습한다. Q-테이블은 각 격자 위치에서 사용 가능한 이동 행동을 표현하며, 반복적인 SARSA 갱신은 탐색 의사결정을 점진적으로 개선한다. 희소 종료 보상(Sparse Terminal Reward)은 탐색 효율성(Exploration Efficiency)과 보상 전파(Reward Propagation)를 특히 중요하게 만든다.

SARSA를 구현할 때 종료 상태 전이(Terminal Transition)를 올바르게 처리하는 것은 필수적이다. 후속 상태가 실제 종료 상태(Terminal State)라면 학습 목표값은 즉시 보상만으로 구성되며, 이후의 행동 가치는 필요하지 않다. 외부 시간 제한으로 인해 에피소드가 중단(Truncation)되는 경우에는 일반적으로 현재 정책으로부터 샘플링된 후속 행동에 해당하는 이후의 가치(Continuation Value)를 유지해야 한다. 이를 통해 인위적인 가치 과소 추정(Artificial Underestimation)을 방지할 수 있다.

SARSA의 성능은 에피소드 누적 보상(Cumulative Episode Reward), 목표 도달 성공률(Goal-Reaching Success Rate), 에피소드 길이(Episode Length), 수렴 특성(Convergence Behavior), 환경 상호작용 횟수(Number of Environmental Interactions)를 이용하여 평가할 수 있다. 동적 계획법(Dynamic Programming)의 기준 해법 및 Q-학습과 비교할 때는 일관된 환경 구성(Environmental Configuration)과 평가 프로토콜(Evaluation Protocol)을 사용해야 한다. 서로 다른 난수 시드(Random Seed)를 이용한 반복 실험은 신뢰할 수 있는 학습 특성과 샘플링 변동성(Sampling Variability)을 구분하는 데 도움이 된다.

SARSA는 고급 온폴리시 제어(Advanced On-Policy Control) 방법을 위한 개념적 및 계산적 기반을 제공한다. SARSA(λ)는 이전에 방문한 상태-행동 쌍에 학습 신호를 분배하기 위해 적격성 추적(Eligibility Trace)을 도입하며, N단계 SARSA(N-Step SARSA)는 부트스트래핑을 수행하기 전에 여러 단계에서 관찰된 보상을 반영한다. 기대 SARSA(Expected SARSA)는 샘플링된 후속 행동 가치를 정책 가중 기댓값(Policy-Weighted Expectation)으로 대체한다. 이러한 확장 방법들은 더욱 효율적이고 유연한 시간차 제어(Temporal Difference Control)로 발전하기 위한 체계적인 기반을 확립한다.

## 05.03 SARSA Lambda and Eligibility Traces [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

SARSA(λ)는 강화학습(Reinforcement Learning)에서 시간적 기여도 할당(Temporal Credit Assignment)을 개선하기 위해 적격성 추적(Eligibility Trace)을 통합한 기존 SARSA 알고리즘의 확장 형태이다. 단일 단계 SARSA(One-Step SARSA)는 각각의 환경 상태 전이 이후 현재 상태-행동 쌍만을 갱신하는 반면, SARSA(λ)는 이전에 방문한 여러 상태-행동 쌍에 학습 신호를 분배한다. 이러한 메커니즘은 경험한 궤적(Experienced Trajectory) 전체에 걸쳐 보상 정보를 더욱 효율적으로 전파할 수 있도록 한다.

시간적 기여도 할당(Temporal Credit Assignment)은 이전의 어떤 의사결정이 관측된 보상(Reward)이나 페널티(Penalty)에 기여했는지를 판단하는 문제를 의미한다. 순차적 의사결정 환경(Sequential Decision-Making Environment)에서는 중요한 결과가 해당 결과의 원인이 되는 행동이 실행된 이후 상당한 시간이 지나서 발생할 수 있다. 기존의 단일 단계 시간차 학습(One-Step Temporal Difference Learning)은 반복적인 상호작용을 통해 이러한 정보를 점진적으로 전파하므로, 이전 의사결정에 의미 있는 가치 조정이 이루어지기까지 많은 에피소드가 필요할 수 있다.

적격성 추적(Eligibility Trace)은 최근에 방문한 상태-행동 쌍에 대한 임시적인 수치 기록을 유지함으로써 이러한 한계를 해결한다. 각각의 추적값(Trace Value)은 특정 상태-행동 쌍이 현재 시간차 오차(Temporal Difference Error)의 일부를 전달받을 수 있는 적격성의 정도를 나타낸다. 최근에 방문한 상태-행동 쌍은 일반적으로 더 높은 적격성 값을 가지며, 이전 상호작용의 영향력은 사전에 정의된 감쇠 메커니즘(Decay Mechanism)에 따라 점진적으로 감소한다.

추적 감쇠 매개변수(Trace-Decay Parameter)라고 불리는 λ는 적격성 추적의 지속 시간과 강도를 제어한다. 이 매개변수의 값은 0에서 1 사이의 범위를 가진다. λ가 0이면 SARSA(λ)는 기존의 단일 단계 SARSA로 축소된다. λ가 1에 가까워질수록 학습 신호는 경험한 궤적의 더 긴 구간에 걸쳐 확장된다. 이를 통해 지연 보상(Delayed Reward)이 이전 의사결정에 더욱 직접적으로 영향을 미칠 수 있으며, 몬테카를로 학습(Monte Carlo Learning)과의 연관성도 강화된다.

SARSA(λ)에서 사용되는 시간차 오차(Temporal Difference Error)는 기존 SARSA의 수식인 δₜ = Rₜ₊₁ + γQ(Sₜ₊₁, Aₜ₊₁) − Q(Sₜ, Aₜ)를 그대로 유지한다. 그러나 단일 단계 SARSA와 달리 이러한 오차는 각각의 적격성 값에 따라 여러 상태-행동 쌍에 적용된다. 결과적으로 단일 환경 상태 전이(Environmental Transition)는 현재 경험한 상태-행동 쌍만을 수정하는 대신, 여러 행동 가치 추정값(Action-Value Estimate)을 동시에 개선할 수 있다.

누적 적격성 추적(Accumulating Eligibility Trace)은 기존의 추적값에 γλ의 곱을 적용하고, 현재 상태-행동 쌍에 해당하는 추적값에 1을 더하는 방식으로 갱신된다. 행동 가치 갱신(Action-Value Update)은 Q(s, a) ← Q(s, a) + αδₜeₜ(s, a)로 표현되며, 여기서 eₜ(s, a)는 적격성 추적값을 나타낸다. 이러한 수식은 각각의 상태-행동 쌍에 대한 최근 방문 이력(Recent Visitation History)에 따라 현재의 학습 신호를 분배한다.

할인율(Discount Factor) γ와 추적 감쇠 매개변수(Trace-Decay Parameter) λ의 결합된 영향은 시간의 흐름에 따라 적격성 값이 얼마나 빠르게 감소하는지를 결정한다. γλ의 곱이 클수록 과거 정보(Historical Information)가 더 오랜 기간 유지되며, 그 값이 작을수록 이전 상호작용의 영향력이 빠르게 감소한다. 이러한 매개변수를 적절하게 선택함으로써 알고리즘은 즉각적인 학습 요구사항과 지연된 보상 정보의 전파 사이에서 균형을 유지할 수 있다.

적격성 추적은 누적 추적(Accumulating Trace)과 대체 추적(Replacing Trace)을 포함하는 다양한 메커니즘을 통해 구현할 수 있다. 누적 추적은 특정 상태-행동 쌍을 다시 방문할 때마다 적격성 값을 증가시키므로, 빈번하게 반복되는 상호작용에 상당한 가중치를 부여할 수 있다. 대체 추적은 현재 상태-행동 쌍의 적격성 값을 1로 재설정하여 반복적인 누적을 제한하며, 반복적으로 등장하는 상태와 행동이 포함된 환경에서 학습 안정성(Learning Stability)을 개선할 수 있다.

SARSA(λ)의 이론적 해석(Theoretical Interpretation)에는 순방향 관점(Forward View)과 역방향 관점(Backward View)이 포함된다. 순방향 관점은 서로 다른 수의 미래 상태 전이에 대응하는 반환값(Return)을 결합하여 학습 목표값(Learning Target)을 구성한다. 이러한 다단계 반환값(Multi-Step Return)은 λ에 따라 가중치가 부여되며, 단기적인 부트스트래핑 예측(Bootstrapped Prediction)과 장기적으로 관찰된 실제 환경 보상을 통합하는 일반화된 학습 목적(Generalized Learning Objective)을 형성한다.

역방향 관점(Backward View)은 적격성 추적을 통해 계산적으로 실용적인 해석을 제공한다. 학습 목표값을 구성하기 전에 여러 미래 상태 전이를 관찰할 때까지 기다리는 대신, 알고리즘은 과거 상호작용에 대한 추적값을 유지하고 새롭게 관찰된 각각의 시간차 오차를 역방향으로 분배한다. 이러한 접근 방식은 온라인 학습(Online Learning)을 지원하는 동시에 기존의 온라인 학습 조건에서 이에 대응하는 순방향 관점의 갱신을 근사한다.

순방향 관점과 역방향 관점 사이의 관계는 시간차 학습(Temporal Difference Learning)과 몬테카를로 방법(Monte Carlo Methods)을 연결하는 기반을 확립한다. 작은 λ값은 단기적인 부트스트래핑(Short-Term Bootstrapping)을 강조하는 반면, 큰 λ값은 더 긴 관측 보상 시퀀스(Observed Reward Sequence)를 반영한다. 적절한 에피소드 기반 조건에서 λ가 1에 가까워질수록 순방향 관점의 람다 반환값(Lambda Return)은 완전한 몬테카를로 반환값(Monte Carlo Return)에 가까워지며, 이러한 학습 접근 방식 사이의 연속적인 스펙트럼을 보여준다.

SARSA(λ)는 경험을 생성하는 정책과 동일한 정책에 따라 후속 행동(Successor Action)을 선택하므로 기존 SARSA의 온폴리시(On-Policy) 특성을 유지한다. 엡실론 탐욕 정책(Epsilon-Greedy Policy)은 전체 학습 과정에서 탐색(Exploration)과 활용(Exploitation) 사이의 균형을 유지할 수 있도록 한다. 적격성 추적은 학습 신호의 전파를 개선하지만, 충분한 탐색, 적절한 학습률(Learning Rate), 신뢰성 있는 환경 상호작용(Environmental Interaction)에 대한 요구사항을 제거하지는 않는다.

실질적인 테이블 기반 구현(Tabular Implementation)은 동일한 상태-행동 차원을 가지는 Q-테이블(Q-Table)과 적격성 추적 테이블(Eligibility-Trace Table)을 모두 유지한다. 각 에피소드가 시작될 때 모든 적격성 추적값은 0으로 초기화된다. 각각의 상호작용 과정에서 알고리즘은 시간차 오차를 계산하고, 현재 적격성 값을 갱신하며, 추적값에 따라 행동 가치를 조정한다. 이후 다음 상태 전이로 진행하기 전에 추적 감쇠(Trace Decay)를 적용한다.

4×4 및 8×8 격자 구조로 구성된 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)은 SARSA(λ)와 단일 단계 SARSA를 비교하기 위한 유용한 실험 플랫폼(Experimental Platform)을 제공한다. 에이전트가 목표 지점에 성공적으로 도달하면 적격성 추적은 종료 보상(Terminal Reward)이 동일한 에피소드에서 이전에 수행된 여러 탐색 의사결정에 영향을 미칠 수 있도록 한다. 이러한 메커니즘은 특히 성공적인 궤적이 상대적으로 긴 희소 보상 환경(Sparse-Reward Environment)에서 샘플 효율성(Sample Efficiency)을 개선할 수 있다.

종료 상태(Terminal State)와 시간 제한에 의한 중단(Time-Limit Truncation)을 올바르게 처리하는 것은 여전히 중요하다. 실제 종료 상태 전이(Genuine Terminal Transition)에서는 이후의 가치(Continuation Value)를 포함하지 않는 학습 목표값이 필요하지만, 그 결과로 발생하는 시간차 오차는 여전히 적격성을 가진 상태-행동 쌍을 갱신해야 한다. 시간 제한에 의한 중단에서는 일반적으로 후속 행동의 부트스트래핑 가치(Bootstrap Value)를 유지한다. 새로운 독립적인 에피소드가 시작될 때는 서로 관련 없는 궤적 사이에서 의도하지 않은 기여도 할당이 발생하지 않도록 적격성 추적값을 초기화한다.

SARSA(λ)의 효과는 서로 다른 λ값, 학습률, 탐색 일정(Exploration Schedule), 난수 시드(Random Seed)를 포함하는 통제된 비교 실험(Controlled Comparison)을 통해 평가해야 한다. 관련 평가 지표에는 누적 보상(Cumulative Reward), 목표 도달 성공률(Goal-Reaching Success Rate), 수렴 속도(Convergence Speed), 환경 상호작용 횟수(Environmental Interaction Count)가 포함된다. 밀집형 적격성 추적(Dense Eligibility Trace) 구현은 각각의 환경 상태 전이 이후 많은 테이블 항목을 갱신할 수 있으므로 계산 오버헤드(Computational Overhead)도 함께 고려해야 한다.

SARSA(λ)는 온폴리시 제어(On-Policy Control), 부트스트래핑(Bootstrapping), 과거 기여도 할당(Historical Credit Assignment)을 통합함으로써 고급 다단계 강화학습(Multi-Step Reinforcement Learning)을 위한 중요한 기반을 확립한다. 적격성 추적은 보상 전파(Reward Propagation)를 가속할 수 있지만, 그 효과는 환경 동역학(Environmental Dynamics)과 매개변수 선택(Parameter Selection)에 따라 달라진다. 이러한 메커니즘에 대한 이해는 N단계 SARSA(N-Step SARSA), 일반화된 반환값 추정(Generalized Return Estimation), 그리고 순차적 경험(Sequential Experience)으로부터 학습하는 더욱 정교한 접근 방식으로 발전하기 위한 기반을 제공한다.

## 05.04 N Step SARSA [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

N단계 SARSA(N-Step SARSA)는 각각의 행동 가치 갱신(Action-Value Update)에 여러 단계에서 관찰된 보상을 반영하는 기존 SARSA 알고리즘의 확장 형태이다. 단일 환경 상태 전이(Environmental Transition)로부터 학습 목표값을 구성하는 대신, 사전에 정의된 연속적인 단계 수에 걸쳐 보상을 누적한 후 후속 상태-행동 쌍으로부터 부트스트래핑(Bootstrapping)을 수행한다. 이러한 메커니즘은 보상 정보의 전파를 개선하고 시간적 기여도 할당(Temporal Credit Assignment)에 더욱 높은 유연성을 제공한다.

N단계 SARSA의 근본적인 목적은 지연 보상(Delayed Reward)이나 희소 보상(Sparse Reward)이 존재하는 환경에서 단일 단계 시간차 학습(One-Step Temporal Difference Learning)의 한계를 해결하는 것이다. 기존 SARSA는 개별 상태 전이를 통해 보상 정보를 역방향으로 전파하므로, 이전 의사결정에 의미 있는 갱신이 이루어지기까지 반복적인 에피소드가 필요할 수 있다. N단계 SARSA는 여러 미래 상호작용에서 획득한 정보가 이전 상태-행동 쌍에 더욱 직접적으로 영향을 미칠 수 있도록 한다.

매개변수 n은 학습 목표값(Learning Target)을 구성할 때 고려되는 환경 상태 전이의 횟수를 정의한다. n이 1이면 알고리즘은 기존의 단일 단계 SARSA(One-Step SARSA)가 된다. n이 증가할수록 학습 목표값은 더 긴 관측 보상 시퀀스(Observed Reward Sequence)를 포함하며, 즉각적인 부트스트래핑에 대한 의존성이 감소한다. 선택된 시간 범위(Horizon)가 에피소드의 종료 시점까지 확장되면 해당 목표값은 완전히 관찰된 반환값(Observed Return)이 된다.

N단계 반환값(N-Step Return)은 부트스트래핑 대상 상태가 실제 에피소드 종료 이전에 존재한다는 조건에서 Gₜ:ₜ₊ₙ = Rₜ₊₁ + γRₜ₊₂ + \... + γⁿ⁻¹Rₜ₊ₙ + γⁿQ(Sₜ₊ₙ, Aₜ₊ₙ)으로 표현된다. 여기서 γ는 할인율(Discount Factor)을 나타내며, Q(Sₜ₊ₙ, Aₜ₊ₙ)는 선택된 시간 범위의 마지막 시점에서 추정된 행동 가치를 의미한다. 이러한 수식은 여러 단계에서 관찰된 보상과 추정된 이후의 가치(Continuation Value)를 결합한다.

이에 대응하는 행동 가치 갱신(Action-Value Update)은 Q(Sₜ, Aₜ) ← Q(Sₜ, Aₜ) + α[Gₜ:ₜ₊ₙ − Q(Sₜ, Aₜ)]로 표현되며, 여기서 α는 학습률(Learning Rate)을 나타낸다. N단계 반환값과 현재 행동 가치 추정값 사이의 차이는 학습 오차(Learning Error)를 정의한다. 이러한 목표값에 여러 실제 보상을 반영함으로써 알고리즘은 단일 갱신 과정에서 더 긴 시간적 구간(Temporal Interval)에 걸쳐 정보를 전달할 수 있다.

N단계 SARSA는 관측된 궤적(Observed Trajectory)과 부트스트래핑 행동(Bootstrap Action)이 모두 학습 대상 정책에 따라 생성되므로 기존 SARSA의 온폴리시(On-Policy) 특성을 유지한다. 알고리즘은 탐색적 의사결정(Exploratory Decision)을 포함하여 실제 행동 전략(Behavioral Strategy)에 의해 선택된 행동의 결과를 평가한다. 이러한 특성은 N단계 SARSA를 서로 다른 목표 정책(Target Policy)을 평가하는 오프폴리시 다단계 방법(Off-Policy Multi-Step Methods)과 구별한다.

N단계 SARSA의 학습 과정에서는 일반적으로 탐색(Exploration)과 활용(Exploitation) 사이의 균형을 유지하기 위해 엡실론 탐욕 정책(Epsilon-Greedy Policy)을 사용한다. 에이전트는 확률 ε로 무작위 행동을 선택하며, 그 외의 경우에는 가장 높은 추정 Q값(Q-Value)을 가진 행동을 선택한다. 각각의 학습 목표값이 일련의 행동과 보상에 의존하기 때문에 충분한 탐색을 유지하는 것이 특히 중요하다. 불충분한 탐색은 샘플링된 궤적(Sampled Trajectory)의 다양성과 유용성을 제한할 수 있다.

n의 선택은 중요한 편향-분산 상충 관계(Bias-Variance Trade-Off)를 발생시킨다. 작은 n값은 기존의 행동 가치 추정값에 더욱 크게 의존하므로, 이러한 추정값이 부정확할 경우 편향(Bias)이 발생할 수 있다. 큰 n값은 더 많은 실제 보상을 반영하여 부트스트래핑에 대한 의존성을 감소시키지만, 확률적 환경(Stochastic Environment)에서는 분산(Variance)을 증가시킬 수 있다. 따라서 가장 효과적인 시간 범위는 보상 발생 시점(Reward Timing), 환경 동역학(Environmental Dynamics), 추정 정확도(Estimation Accuracy)에 따라 달라진다.

N단계 SARSA는 과거 경험(Historical Experience)이 학습에 기여하는 방식에서 SARSA(λ)와 차이가 있다. SARSA(λ)는 이전에 방문한 상태-행동 쌍에 시간차 오차(Temporal Difference Error)를 분배하기 위해 적격성 추적(Eligibility Trace)을 사용하는 반면, N단계 SARSA는 고정된 수의 상태 전이에 걸쳐 명시적인 반환값(Explicit Return)을 구성한다. 두 접근 방식 모두 단일 단계 학습을 확장하지만, 시간적 기여도 할당과 계산 요구사항(Computational Requirements)을 관리하기 위해 서로 다른 메커니즘을 사용한다.

N단계 SARSA를 구현하기 위해서는 최근의 상태(State), 행동(Action), 보상(Reward)을 임시로 저장해야 한다. 상태 전이를 관찰한 직후 즉시 갱신할 수 있는 단일 단계 SARSA와 달리, N단계 SARSA는 일반적으로 충분한 미래 경험(Future Experience)이 확보될 때까지 기다린다. 선택된 시간 범위가 상대적으로 짧은 경우에는 전체 궤적을 저장하지 않고도 이동 버퍼(Rolling Buffer) 또는 순환 버퍼(Circular Buffer)를 이용하여 필요한 상호작용 이력을 효율적으로 유지할 수 있다.

학습 과정에서 갱신 인덱스(Update Index)는 현재 환경의 시간 단계(Environmental Time Step)에 비해 지연된다. n회의 상태 전이를 관찰한 후 알고리즘은 완전한 N단계 목표값(N-Step Target)을 확보한 가장 이른 상태-행동 쌍을 갱신한다. 추가적인 상태 전이가 수집됨에 따라 갱신 윈도우(Update Window)는 궤적을 따라 순방향으로 이동한다. 이러한 중첩 갱신 과정(Overlapping Update Process)은 각각의 목표값에 여러 미래 보상을 반영하면서 점진적 학습(Incremental Learning)을 수행할 수 있도록 한다.

에피소드 종료(Episode Termination)에는 특별한 처리가 필요하다. 궤적의 종료 시점에 가까운 상태-행동 쌍의 경우 남아 있는 미래 상태 전이의 횟수가 n보다 작을 수 있기 때문이다. 이러한 경우 학습 목표값은 이후의 가치(Continuation Value)를 포함하지 않고 실제 종료 이전에 관찰된 할인 보상(Discounted Reward)만을 포함한다. 알고리즘은 모든 관련 상태-행동 쌍이 적절한 학습 신호(Learning Signal)를 전달받을 수 있도록 마지막 환경 상호작용 이후에도 보류 중인 갱신(Pending Update)을 계속 처리해야 한다.

시간 제한에 의한 중단(Time-Limit Truncation)은 실제 종료(Genuine Termination)와 구별되어야 한다. 외부 시간 제한으로 인해 에피소드가 중단되더라도 기반 의사결정 과정(Underlying Decision Process)에는 여전히 의미 있는 미래 보상이 존재할 수 있다. 따라서 보류 중인 N단계 목표값은 중단 경계(Truncation Boundary)에서 적절한 부트스트래핑 가치(Bootstrap Value)를 유지해야 한다. 중단된 모든 궤적을 종료된 것으로 잘못 처리하면 학습된 행동 가치 함수(Action-Value Function)에 체계적인 과소 추정(Systematic Underestimation)이 발생할 수 있다.

실질적인 구현(Practical Implementation)에는 4×4 및 8×8 격자 구조로 구성된 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)을 사용할 수 있다. 에이전트는 상태 전이를 수집하고, 할인 보상을 누적하며, N단계 반환값을 사용하여 Q-테이블(Q-Table)을 갱신함으로써 경로 탐색 전략(Navigation Strategy)을 학습한다. 성공적인 궤적이 목표 지점에 도달하면 종료 보상(Terminal Reward)은 각각의 다단계 학습 목표값(Multi-Step Learning Target)을 통해 이전의 여러 상태-행동 쌍에 직접적인 영향을 미칠 수 있다.

실험적 비교(Experimental Comparison)에서는 일관된 환경 구성(Environmental Configuration)과 학습 예산(Training Budget)을 유지하면서 n = 1, 2, 4, 8, 16과 같은 서로 다른 시간 범위의 길이를 검토해야 한다. 평가 지표(Evaluation Metric)에는 에피소드 누적 보상(Cumulative Episode Reward), 목표 도달 성공률(Goal-Reaching Success Rate), 에피소드 길이(Episode Length), 수렴 속도(Convergence Speed), 환경 상호작용 횟수(Environmental Interaction Count)가 포함될 수 있다. 서로 다른 난수 시드(Random Seed)를 이용한 반복 실험은 학습 효율성과 안정성에서 나타나는 신뢰할 수 있는 차이를 식별하는 데 도움이 된다.

테이블 기반 N단계 SARSA(Tabular N-Step SARSA)의 수렴 특성(Convergence Behavior)은 적절한 학습률, 충분한 상태-행동 탐색(State-Action Exploration), 유계 보상(Bounded Reward), 적절한 정책 개선 조건(Policy Improvement Condition)에 따라 달라진다. 더 큰 n값이 반드시 빠른 수렴이나 우수한 성능을 보장하는 것은 아니다. 긴 시간 범위(Long Horizon)는 갱신 지연(Update Delay)과 더 큰 목표값 변동성(Target Variability)을 발생시킬 수 있으므로, 신뢰성 있는 학습 결과를 달성하기 위해서는 체계적인 매개변수 선택(Systematic Parameter Selection)이 필수적이다.

N단계 SARSA는 단일 단계 시간차 제어(One-Step Temporal Difference Control), 몬테카를로 학습(Monte Carlo Learning), 적격성 추적 방법(Eligibility-Trace Methods)을 연결하는 중요한 개념적 기반을 제공한다. 다단계 반환값(Multi-Step Return)을 명시적으로 구성하는 방식은 N단계 Q-학습(N-Step Q-Learning)과 일반화된 반환값 추정(Generalized Return Estimation)을 포함하는 고급 강화학습 알고리즘을 위한 재사용 가능한 기반을 확립한다. 이러한 메커니즘에 대한 이해는 부트스트래핑, 경험 활용(Experience Utilization), 장기적 기여도 할당(Long-Term Credit Assignment) 사이의 균형을 유지하는 효율적인 학습 시스템을 설계하는 데 필수적이다.

## 05.05 Q Learning Off Policy TD Control [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Q-학습(Q-Learning)은 에이전트가 직접적인 환경 상호작용(Environmental Interaction)을 통해 최적 행동 가치를 학습할 수 있도록 하는 기본적인 오프폴리시 시간차 제어(Off-Policy Temporal Difference Control) 알고리즘이다. 동적 계획법(Dynamic Programming)과 달리 상태 전이 확률(Transition Probability)이나 보상 함수(Reward Function)에 대한 명시적인 지식을 요구하지 않는다. 알고리즘은 관찰된 보상과 미래에 달성할 수 있는 최대 행동 가치의 추정값을 결합하여 최적의 의사결정 전략(Decision-Making Strategy)을 점진적으로 구축한다.

Q-학습의 주요 목적은 상태 s에서 행동 a를 선택한 후 최적 정책(Optimal Policy)을 따를 때 획득할 수 있는 최대 기대 누적 할인 보상(Maximum Expected Cumulative Discounted Reward)을 나타내는 최적 행동 가치 함수(Optimal Action-Value Function) Q\\\*(s, a)를 추정하는 것이다. 충분히 정확한 행동 가치가 학습되면 각 상태에서 가장 높은 추정 Q값(Q-Value)을 가진 행동을 선택함으로써 최적 정책을 도출할 수 있다.

Q-학습의 기본적인 갱신 규칙(Update Rule)은 Q(Sₜ, Aₜ) ← Q(Sₜ, Aₜ) + α[Rₜ₊₁ + γ maxₐ Q(Sₜ₊₁, a) − Q(Sₜ, Aₜ)]로 표현된다. 여기서 α는 학습률(Learning Rate)을 나타내며, γ는 할인율(Discount Factor)을 의미한다. 대괄호 내부의 표현식은 시간차 오차(Temporal Difference Error)를 정의하며, 현재 행동 가치 추정값과 관찰된 상태 전이로부터 구성된 학습 목표값(Learning Target) 사이의 불일치를 측정한다.

Q-학습의 학습 목표값은 최적 행동 가치와 후속 의사결정의 최대 기대 가치(Maximum Expected Value) 사이의 재귀적 관계(Recursive Relationship)를 확립하는 벨만 최적 방정식(Bellman Optimality Equation)으로부터 도출된다. 샘플링된 환경 상태 전이(Sampled Environmental Transition)를 통해 이러한 관계를 반복적으로 근사함으로써 Q-학습은 가능한 모든 환경 결과를 명시적으로 열거하지 않고도 최적 행동 가치 함수를 향한 점진적인 확률적 갱신(Incremental Stochastic Update)을 수행한다.

Q-학습의 오프폴리시(Off-Policy) 특성은 행동 정책(Behavior Policy)과 목표 정책(Target Policy)의 구분에서 비롯된다. 행동 정책은 환경 상호작용 과정에서 실제로 실행되는 행동을 결정하는 반면, 목표 정책은 학습 대상이 되는 행동 가치를 결정한다. 따라서 Q-학습은 탐색 정책(Exploratory Policy)을 사용하여 경험을 수집하는 동시에 탐욕적 목표 정책(Greedy Target Policy)의 가치를 추정할 수 있다.

이러한 구분은 Q-학습과 SARSA 사이의 핵심적인 차이점을 나타낸다. SARSA는 행동 정책에 의해 실제로 선택된 다음 행동을 사용하여 학습 목표값을 구성하는 반면, Q-학습은 후속 상태(Successor State)에서 가장 높은 추정 행동 가치를 사용한다. 결과적으로 SARSA는 지속적인 탐색으로 인해 발생하는 결과를 가치 추정에 반영하지만, Q-학습은 미래에 최적의 행동을 선택함으로써 발생하는 결과를 추정한다.

탐색(Exploration)은 일반적으로 엡실론 탐욕 행동 정책(Epsilon-Greedy Behavior Policy)을 통해 구현된다. 에이전트는 확률 ε로 무작위 행동을 선택하며, 그 외의 경우에는 가장 높은 추정 Q값을 가진 행동을 선택한다. 탐색적 행동(Exploratory Action)이 학습 경험(Training Experience)을 생성하더라도 Q-학습의 목표값은 탐욕적 특성을 유지한다. 이러한 분리는 에이전트가 대체 전략(Alternative Strategy)을 탐색하면서 최적 행동 가치 함수를 점진적으로 학습할 수 있도록 한다.

테이블 기반 Q-학습(Tabular Q-Learning)은 행이 이산 상태(Discrete State)에 대응하고 열이 사용 가능한 행동에 대응하는 2차원 Q-테이블(Q-Table)을 사용하여 행동 가치를 표현한다. 각각의 테이블 항목(Table Entry)은 특정 상태-행동 쌍(State-Action Pair)에 해당하는 기대 누적 할인 보상의 추정값을 저장한다. 테이블은 일반적으로 0으로 초기화되며, 반복적인 환경 상호작용과 시간차 갱신(Temporal Difference Update)을 통해 점진적으로 개선된다.

학습 과정은 환경을 초기화하고 행동 정책에 따라 최초 행동을 선택하는 것부터 시작된다. 해당 행동을 실행한 후 에이전트는 즉시 보상(Immediate Reward)과 후속 상태를 관찰하고, 후속 상태의 최대 행동 가치(Maximum Successor Action Value)를 계산하며, 해당 Q-테이블 항목을 갱신한다. 이러한 과정은 에피소드(Episode)가 종료될 때까지 지속되며, 이후 축적된 행동 가치 추정값을 사용하여 새로운 에피소드를 시작한다.

결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)은 테이블 기반 Q-학습을 구현하고 평가하기 위한 실질적인 실험 플랫폼(Experimental Platform)을 제공한다. 환경은 시작 위치, 이동 가능한 얼음 표면, 위험한 구멍(Hole), 지정된 목표 지점으로 구성된 격자(Grid)로 이루어진다. 에이전트는 구멍을 회피하면서 목표 지점에 도달하기 위한 이동 행동을 선택한다. 미끄러짐 상태 전이(Slippery Transition)를 비활성화하면 확률적 이동 불확실성(Stochastic Movement Uncertainty)으로부터 학습 특성을 분리할 수 있다.

4×4 프로즌레이크 구성(FrozenLake Configuration)은 16개의 이산 상태와 4개의 이동 행동으로 구성되며, 총 64개의 항목을 가진 Q-테이블을 생성한다. 상대적으로 작은 상태 공간(State Space)은 개별 Q값 갱신, 보상 전파(Reward Propagation), 정책 개선(Policy Improvement), 수렴 특성(Convergence Behavior)을 분석하는 데 적합하다. 학습된 행동 가치는 동일한 보상 및 상태 전이 구성에서 동적 계획법의 기준 해법(Reference Solution)과 비교할 수 있다.

8×8 프로즌레이크 구성은 상태 공간을 64개의 이산 상태로 확장하며, 총 256개의 항목을 포함하는 Q-테이블을 요구한다. 더욱 긴 탐색 궤적(Navigation Trajectory)과 복잡한 장애물 배치(Obstacle Arrangement)는 탐색 요구사항을 증가시키고 지연 보상의 전파를 더욱 어렵게 만든다. 두 가지 구성을 비교함으로써 환경 복잡성(Environmental Complexity)이 샘플 효율성(Sample Efficiency), 학습 소요 시간(Training Duration), 정책 수렴(Policy Convergence)에 미치는 영향을 확인할 수 있다.

신뢰성 있는 Q-학습 구현을 위해서는 종료 상태 전이(Terminal Transition)를 올바르게 처리하는 것이 필수적이다. 에이전트가 실제 종료 상태(Genuine Terminal State)에 도달하면 학습 목표값은 후속 행동 가치를 포함하지 않고 즉시 보상만으로 구성된다. 외부 시간 제한으로 인해 에피소드가 중단(Time-Limit Truncation)되는 경우에는 일반적으로 후속 상태의 최대 행동 가치를 목표값에 유지해야 한다. 이를 통해 Q-테이블에서 인위적인 과소 추정(Artificial Underestimation)이 발생하는 것을 방지할 수 있다.

적절한 조건에서 테이블 기반 Q-학습은 최적 행동 가치 함수로 수렴한다. 이러한 조건에는 유한 정상 마르코프 의사결정 과정(Finite Stationary Markov Decision Process), 유계 보상(Bounded Reward), 모든 관련 상태-행동 쌍에 대한 충분한 방문(Sufficient Visitation), 표준 확률적 근사 요구사항(Stochastic Approximation Requirements)을 충족하는 학습률이 포함된다. 그러나 제한된 학습 예산(Finite Training Budget)과 고정 학습률(Constant Learning Rate)은 일반적으로 정확한 수렴(Exact Convergence)을 보장하지 않는다.

Q-학습의 중요한 한계 중 하나는 최대화 편향(Maximization Bias)이다. 이는 최대 연산자(Maximum Operator)가 부정확하거나 잡음이 포함된 행동 가치 추정값 중에서 최댓값을 선택할 때 발생한다. 양의 추정 오차(Positive Estimation Error)가 우선적으로 선택될 수 있으며, 결과적으로 미래 반환값에 대한 체계적인 과대 추정(Systematic Overestimation)이 발생한다. 결정론적 환경은 일부 불확실성의 원인을 감소시키지만 추정 오차는 여전히 발생할 수 있다. 이중 Q-학습(Double Q-Learning)은 이러한 한계를 해결하기 위한 기반을 제공한다.

기대 SARSA(Expected SARSA)는 기존 SARSA에서 사용되는 샘플링된 후속 행동 가치(Sampled Successor-Action Value)를 사용 가능한 모든 후속 행동에 대한 기댓값(Expectation)으로 대체함으로써 시간차 제어를 확장한다. 학습 목표값은 Rₜ₊₁ + γΣₐ π(a\|Sₜ₊₁)Q(Sₜ₊₁, a)로 표현되며, 여기서 π는 목표 정책을 나타낸다. 이러한 수식은 추정된 행동 가치와 각각에 대응하는 행동 선택 확률(Action-Selection Probability)을 모두 반영한다.

기대 SARSA는 행동 정책과 목표 정책 사이의 관계에 따라 온폴리시(On-Policy) 또는 오프폴리시(Off-Policy) 조건에서 모두 동작할 수 있다. 두 정책이 동일한 경우에는 에이전트의 현재 행동 전략으로부터 발생하는 기대 결과(Expected Outcome)를 평가한다. 목표 정책이 탐욕적인 경우에는 후속 행동 가치의 기댓값이 최대 Q값과 동일해지므로, 갱신 방식은 기존 Q-학습과 동일해진다.

기대 SARSA는 단일 후속 행동을 샘플링하는 대신 명시적인 기댓값(Explicit Expectation)을 계산함으로써 후속 행동 샘플링(Successor-Action Sampling)과 관련된 목표값 분산(Target Variance)의 구성 요소를 제거한다. 이러한 특성은 학습 안정성(Learning Stability)을 개선하고 더욱 효과적인 학습률 선택을 가능하게 할 수 있다. 그러나 기댓값을 계산하는 과정은 추가적인 계산 요구사항(Computational Requirements)을 발생시키며, 특히 사용 가능한 행동의 수가 많아질수록 이러한 요구사항은 증가한다.

Q-학습, SARSA, 기대 SARSA를 포함하는 비교 실험(Comparative Experiment)에서는 일관된 프로즌레이크 환경 구성, 할인율, 탐색 일정(Exploration Schedule), 학습 예산(Training Budget), 평가 프로토콜(Evaluation Protocol)을 유지해야 한다. 관련 성능 지표(Performance Metric)에는 누적 보상(Cumulative Reward), 목표 도달 성공률(Goal-Reaching Success Rate), 수렴 속도(Convergence Speed), 행동 가치 추정 오차(Action-Value Estimation Error), 환경 상호작용 횟수(Environmental Interaction Count)가 포함된다. 여러 난수 시드(Random Seed)를 사용하면 실험 신뢰성(Experimental Reliability)을 개선할 수 있다.

Q-학습과 기대 SARSA는 행동 정책, 목표 정책, 부트스트래핑(Bootstrapping), 행동 가치 추정(Action-Value Estimation)이 상호작용하는 방식을 보여줌으로써 고급 강화학습(Advanced Reinforcement Learning)을 위한 필수적인 기반을 확립한다. 이러한 알고리즘의 테이블 기반 구현(Tabular Implementation)은 이후 발전 과정에서 다단계 오프폴리시 학습(Multi-Step Off-Policy Learning), 모델 기반 계획(Model-Based Planning), 함수 근사(Function Approximation), 신경망 기반 가치 추정(Neural Network-Based Value Estimation)을 도입하기에 앞서 투명한 실험적 기준선(Experimental Baseline)을 제공한다.

## 05.06 N Step Q Learning [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

N단계 Q-학습(N-Step Q-Learning)은 각각의 행동 가치 갱신(Action-Value Update)에 여러 단계에서 관찰된 보상을 반영함으로써 기존의 단일 단계 Q-학습(One-Step Q-Learning)을 확장한다. 즉시 보상(Immediate Reward)과 추정된 최대 후속 행동 가치(Maximum Estimated Successor Action Value)에만 의존하는 대신, 여러 연속적인 환경 상태 전이(Environmental Transition)에 걸쳐 학습 목표값을 구성한다. 이러한 접근 방식은 순차적 의사결정 문제(Sequential Decision-Making Problem)에서 보상 전파를 가속하고 시간적 기여도 할당(Temporal Credit Assignment)을 개선할 수 있다.

N단계 Q-학습의 근본적인 목적은 단일 단계 시간차 갱신(One-Step Temporal Difference Update)의 제한적인 시간적 범위(Temporal Reach)를 극복하는 것이다. 희소 보상(Sparse Reward)이나 지연 보상(Delayed Reward)이 존재하는 환경에서 기존 Q-학습은 가치 있는 정보가 이전 상태-행동 쌍에 도달하기까지 수많은 상호작용을 요구할 수 있다. 다단계 학습(Multi-Step Learning)은 단일 관측 보상이 여러 단계 이전에 수행된 의사결정에 영향을 미칠 수 있도록 하여 샘플 효율성(Sample Efficiency)을 개선할 수 있다.

매개변수 n은 학습 목표값(Learning Target)에 포함되는 상태 전이의 횟수를 결정한다. n이 1이면 알고리즘은 기존의 Q-학습으로 축소된다. 더 큰 n값은 추정된 미래 행동 가치로부터 부트스트래핑(Bootstrapping)을 수행하기 전에 더 긴 관측 보상 시퀀스(Observed Reward Sequence)를 반영한다. 이러한 확장은 단기 시간 범위의 시간차 학습(Short-Horizon Temporal Difference Learning)과 실제 환경 경험에 기반한 장기 시간 범위의 반환값 추정(Longer-Horizon Return Estimation) 사이의 관계를 확립한다.

일반적으로 사용되는 보정되지 않은 N단계 Q-학습 목표값(Uncorrected N-Step Q-Learning Target)은 선택된 시간 범위 내에서 실제 종료가 발생하지 않았다는 조건에서 Gₜ:ₜ₊ₙ = Rₜ₊₁ + γRₜ₊₂ + \... + γⁿ⁻¹Rₜ₊ₙ + γⁿ maxₐ Q(Sₜ₊ₙ, a)로 표현된다. 관찰된 보상은 실제 경험(Actual Experience)을 나타내며, 마지막 최대 행동 가치는 탐욕적 이후 가치 추정(Greedy Continuation Estimate)을 나타낸다. 그러나 중간 단계의 탐색적 행동(Intermediate Exploratory Action)은 이러한 목표값에 오프폴리시 편향(Off-Policy Bias)을 발생시킬 수 있다.

이에 대응하는 행동 가치 갱신(Action-Value Update)은 Q(Sₜ, Aₜ) ← Q(Sₜ, Aₜ) + α[Gₜ:ₜ₊ₙ − Q(Sₜ, Aₜ)]로 표현된다. 여기서 α는 학습률(Learning Rate)을 나타내며, γ는 반환값 계산에 사용되는 할인율(Discount Factor)을 의미한다. 구성된 반환값과 현재 행동 가치 추정값 사이의 차이는 갱신의 크기와 방향을 결정하며, 보상 정보가 여러 시간적 구간(Temporal Interval)에 걸쳐 전파될 수 있도록 한다.

N단계 Q-학습은 주로 목표 정책(Target Policy)을 처리하는 방식에서 N단계 SARSA(N-Step SARSA)와 차이가 있다. N단계 SARSA는 부트스트래핑 대상 상태(Bootstrap State)에서 현재 행동 정책(Behavior Policy)에 의해 선택된 행동을 평가하는 반면, 기본적인 N단계 Q-학습 목표값은 최대 추정 행동 가치를 사용한다. 그러나 마지막 행동 가치만을 최댓값으로 대체하는 것은 탐색적 행동 정책에 의해 생성된 중간 행동의 영향을 완전히 보정하지 못한다.

이러한 차이는 다단계 오프폴리시 학습(Multi-Step Off-Policy Learning)에서 근본적인 문제를 발생시킨다. 단일 단계 Q-학습은 서로 다른 행동 정책에 의해 생성된 상태 전이를 직접 사용할 수 있지만, 다단계 반환값(Multi-Step Return)은 샘플링된 궤적(Sampled Trajectory) 내부의 후속 행동에 의존한다. 이러한 행동이 목표 정책에서 선호하는 행동과 다를 경우, 관측된 보상 시퀀스는 해당 목표 정책에 따른 기대 반환값(Expected Return)을 정확하게 표현하지 못할 수 있다.

중요도 샘플링(Importance Sampling)은 행동 정책과 목표 정책 사이의 차이를 보정하기 위한 이론적으로 타당한 메커니즘을 제공한다. 중요도 샘플링은 확률 비율(Probability Ratio)인 π(Aₖ\|Sₖ)/b(Aₖ\|Sₖ)에 기반하여 가중치를 할당하며, 여기서 π는 목표 정책을 나타내고 b는 행동 정책을 나타낸다. 행동 정책이 목표 정책에서 선택 가능한 행동을 충분히 포함한다는 조건에서 이러한 확률 비율의 곱은 중간 단계에서 샘플링된 행동의 영향을 보정할 수 있다.

탐욕적 목표 정책(Greedy Target Policy)의 경우, 중간 단계에서 샘플링된 행동이 해당 정책에서 0의 선택 확률을 가지면 중요도 샘플링 비율(Importance Sampling Ratio)은 0이 된다. 이러한 보정은 목표 정책과 일치하지 않는 궤적의 기여를 제거하지만, 유용한 다단계 갱신(Multi-Step Update)의 횟수를 상당히 감소시킬 수 있다. 또한 확률 비율의 곱은 높은 분산(High Variance)을 발생시킬 수 있으며, 특히 긴 학습 시간 범위와 정책 간의 상당한 차이가 결합되는 경우 이러한 문제가 심화될 수 있다.

대안적인 오프폴리시 방법(Alternative Off-Policy Methods)은 서로 다른 반환값 구성 메커니즘(Return Construction Mechanism)을 통해 이러한 문제를 해결한다. 트리 백업(Tree Backup)은 명시적인 중요도 샘플링 비율을 요구하지 않고 목표 정책의 기댓값(Target-Policy Expectation)을 반영하는 반면, 리트레이스(Retrace)는 절단된 중요도 가중치(Truncated Importance Weight)를 사용하여 오프폴리시 궤적(Off-Policy Trajectory)의 영향력을 제어한다. 이러한 접근 방식은 다단계 학습이 보상 전파(Reward Propagation), 정책 일관성(Policy Consistency), 통계적 안정성(Statistical Stability) 사이의 균형을 유지하는 방법을 보여준다.

n의 선택에는 부트스트래핑 편향(Bootstrapping Bias), 샘플링 분산(Sampling Variance), 오프폴리시 불일치(Off-Policy Mismatch) 사이의 상충 관계(Trade-Off)가 존재한다. 짧은 시간 범위는 기존 행동 가치 추정값에 더욱 크게 의존하지만, 중간 단계의 탐색적 의사결정을 적게 포함한다. 긴 시간 범위는 더 많은 관측 보상을 반영하지만 분산과 정책 불일치를 증가시킬 수 있다. 따라서 n을 증가시키는 것이 반드시 학습 성능을 개선하거나 최적 행동 가치로의 수렴을 보장하는 것은 아니다.

실질적인 테이블 기반 구현(Tabular Implementation)은 Q-테이블(Q-Table)과 함께 최근 상태(State), 행동(Action), 보상(Reward)을 저장하기 위한 임시 저장 공간(Temporary Storage)을 유지한다. 충분한 상태 전이가 수집되면 알고리즘은 해당 할인 반환값(Discounted Return)을 구성하고 갱신 조건을 충족하는 가장 이른 상태-행동 쌍을 갱신한다. 순환 버퍼(Circular Buffer)는 필요한 상호작용 이력을 효율적으로 관리할 수 있으며, 중요도 샘플링 보정(Importance Sampling Correction)을 구현할 때는 추가적인 정책 확률(Policy Probability)을 저장할 수 있다.

실제 에피소드 종료(Genuine Episode Termination)가 발생하면 종료 상태에 도달하는 모든 학습 목표값에서 부트스트래핑 항(Bootstrap Term)을 제거해야 한다. 또한 알고리즘은 종료 이전에 획득한 사용 가능한 보상을 이용하여 남아 있는 보류 중인 갱신(Pending Update)을 처리해야 한다. 반면 시간 제한에 의한 중단(Time-Limit Truncation)의 경우에는 일반적으로 중단 경계(Truncation Boundary)에서 적절한 이후의 가치(Continuation Value)를 유지해야 한다. 이를 통해 불완전한 궤적(Incomplete Trajectory)이 미래 보상을 가지지 않는 것으로 잘못 해석되는 것을 방지할 수 있다.

4×4 및 8×8 격자 구조로 구성된 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)은 N단계 Q-학습을 평가하기 위한 실질적인 실험 플랫폼(Experimental Platform)을 제공한다. 성공적인 경로 탐색 궤적(Navigation Trajectory)은 종료 보상(Terminal Reward)을 생성하며, 이러한 보상은 다단계 반환값을 통해 이전의 여러 상태-행동 쌍에 영향을 미칠 수 있다. 더 큰 격자 환경은 더욱 긴 궤적과 높은 탐색 난이도(Exploration Challenge)를 제공하므로, 보상 전파와 학습 효율성(Learning Efficiency)의 차이를 더욱 명확하게 관찰할 수 있다.

실험적 비교(Experimental Comparison)에서는 일관된 환경 구성(Environmental Configuration), 탐색 일정(Exploration Schedule), 상호작용 예산(Interaction Budget)을 유지하면서 n = 1, 2, 4, 8, 16과 같은 시간 범위의 길이를 검토할 수 있다. 평가 지표(Evaluation Metric)에는 누적 보상(Cumulative Reward), 목표 도달 성공률(Goal-Reaching Success Rate), 수렴 속도(Convergence Speed), 동적 계획법(Dynamic Programming)의 기준 해법(Reference Solution)과 비교한 행동 가치 추정 오차(Action-Value Estimation Error)가 포함되어야 한다. 보정된 다단계 목표값(Corrected Multi-Step Target)과 보정되지 않은 다단계 목표값(Uncorrected Multi-Step Target)은 구분하여 평가해야 한다.

N단계 Q-학습은 다단계 반환값 추정(Multi-Step Return Estimation), 탐욕적 부트스트래핑(Greedy Bootstrapping), 탐색 정책에 의해 생성된 경험을 통합함으로써 고급 오프폴리시 강화학습(Advanced Off-Policy Reinforcement Learning)을 위한 중요한 기반을 확립한다. 이러한 알고리즘의 한계는 학습 시간 범위가 확장됨에 따라 정책 보정(Policy Correction)이 더욱 중요해지는 이유를 보여준다. 이러한 원리는 경험 재현(Experience Replay), 모델 기반 계획(Model-Based Planning), 신경망 기반 가치 추정(Neural Network-Based Value Estimation)의 후속 발전을 지원하는 핵심적인 기반이 된다.

## 05.07 Dyna Q Integrating Planning and Learning [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Dyna-Q는 직접 학습(Direct Learning), 환경 모델 구축(Environmental Model Construction), 계획(Planning)을 하나의 통합된 계산 프레임워크(Unified Computational Framework) 내에서 결합하는 강화학습 아키텍처(Reinforcement Learning Architecture)이다. 실제 환경 상호작용을 통해서만 행동 가치를 갱신하는 기존 Q-학습(Q-Learning)과 달리, Dyna-Q는 학습된 모델을 사용하여 모의 경험(Simulated Experience)을 생성한다. 이러한 통합은 에이전트가 이전에 획득한 경험으로부터 추가적인 학습 기회를 확보할 수 있도록 한다.

Dyna-Q의 기본 원리는 실제 환경 경험(Actual Environmental Experience)이 상호 보완적인 두 가지 목적에 활용된다는 것이다. 첫째, 관측된 상태 전이는 시간차 학습(Temporal Difference Learning)을 통해 행동 가치 함수(Action-Value Function)를 직접 개선한다. 둘째, 이러한 상태 전이는 내부 환경 모델(Internal Environmental Model)을 구축하기 위한 정보를 제공한다. 이후 학습된 모델은 추가적인 물리적 상호작용 없이 행동 가치 갱신을 지원하는 모의 상태 전이(Simulated Transition)를 생성한다.

Dyna-Q 아키텍처는 직접 강화학습(Direct Reinforcement Learning), 모델 학습(Model Learning), 계획(Planning)이라는 세 가지 상호 연결된 과정으로 구성된다. 직접 학습은 관측된 보상과 후속 상태를 사용하여 Q-테이블(Q-Table)을 갱신한다. 모델 학습은 환경의 상태 전이 동역학(Transition Dynamics)과 보상 특성(Reward Behavior)을 기록하거나 추정한다. 계획은 학습된 모델을 사용하여 가상 경험(Hypothetical Experience)을 생성함으로써 에이전트가 실제 환경 상호작용 사이의 시간 동안 의사결정 전략(Decision-Making Strategy)을 개선할 수 있도록 한다.

결정론적 환경(Deterministic Environment)에서 환경 모델은 경험한 각각의 상태-행동 쌍(State-Action Pair)을 관측된 보상 및 후속 상태(Successor State)에 대응시키는 테이블로 표현할 수 있다. 에이전트가 행동을 실행할 때마다 해당 모델 항목(Model Entry)은 가장 최근의 관측값을 사용하여 갱신된다. 확률적 환경(Stochastic Environment)에서는 더욱 정교한 모델이 여러 가능한 결과를 정확하게 표현하기 위해 상태 전이 확률(Transition Probability)과 보상 분포(Reward Distribution)를 추정할 수 있다.

직접 학습과 계획은 모두 일반적으로 기존 Q-학습 갱신 규칙(Q-Learning Update Rule)을 사용하며, 이는 Q(s, a) ← Q(s, a) + α[r + γ maxₐ′ Q(s′, a′) − Q(s, a)]로 표현된다. 두 과정의 주요 차이점은 상태 전이 정보(Transition Information)의 출처에 있다. 직접 학습은 실제 환경 관측값(Actual Environmental Observation)을 사용하는 반면, 계획은 학습된 환경 모델에 의해 생성된 보상과 후속 상태를 사용한다.

계획 매개변수(Planning Parameter) n은 각각의 실제 환경 상호작용 이후 수행되는 모의 갱신(Simulated Update)의 횟수를 결정한다. n이 0이면 Dyna-Q는 기존 Q-학습으로 축소된다. n을 증가시키면 에이전트는 내부 모델(Internal Model)을 사용하여 추가적인 학습 갱신을 수행할 수 있다. 그러나 더 큰 계획 예산(Planning Budget)은 계산 요구사항(Computational Requirements)을 증가시키며, 학습된 환경 모델이 불완전하거나 오래된 경우 부정확성을 증폭시킬 수 있다.

각각의 계획 반복(Planning Iteration) 과정에서 기존 Dyna-Q 알고리즘은 이전에 경험한 상태-행동 쌍을 무작위로 선택하고, 모델로부터 해당 상태-행동 쌍의 예측 보상(Predicted Reward)과 후속 상태를 가져온다. 이렇게 생성된 모의 상태 전이는 직접 학습에서 사용되는 것과 동일한 행동 가치 갱신(Action-Value Update)을 통해 처리된다. 반복적인 계획 과정은 에이전트가 이전에 탐색한 영역을 물리적으로 다시 방문하지 않고도 해당 영역 전체에 가치 있는 정보를 전파할 수 있도록 한다.

Dyna-Q는 환경 상호작용에 많은 비용과 시간이 소요되거나 운영상의 제약(Operational Constraint)이 존재하는 경우 샘플 효율성(Sample Efficiency)을 크게 개선할 수 있다. 경로 탐색(Navigation) 및 로봇 응용 분야(Robotic Application)에서는 모의 계획 갱신을 통해 효과적인 정책을 획득하는 데 필요한 물리적 이동 횟수를 감소시킬 수 있다. 그러나 추가적인 탐색이나 적절한 모델 가정(Model Assumption)이 필요한 정보를 제공하지 않는다면, 계획만으로는 알려지지 않은 환경 동역학(Environmental Dynamics)을 독립적으로 발견할 수 없다.

Dyna-Q+는 최근에 실행되지 않은 행동을 에이전트가 조사하도록 유도하는 탐색 보너스(Exploration Bonus)를 도입함으로써 기존 Dyna-Q를 확장한다. 이러한 확장은 이전에 학습한 상태 전이 동역학이나 보상 조건이 변화할 수 있는 비정상 환경(Nonstationary Environment)에서 특히 유용하다. 기존 Dyna-Q는 오래된 모델 예측값(Outdated Model Prediction)에 지속적으로 의존할 수 있는 반면, Dyna-Q+는 새로운 환경 탐색을 통해 주기적인 검증(Periodic Verification)을 촉진한다.

Dyna-Q+의 탐색 보너스는 일반적으로 r⁺ = r + κ√τ로 표현된다. 여기서 r은 예측된 환경 보상(Predicted Environmental Reward)을 나타내고, κ는 탐색 보너스 계수(Exploration Bonus Coefficient)를 의미하며, τ는 해당 상태에서 대응하는 행동이 마지막으로 실행된 이후 경과한 실제 환경 시간 단계(Environmental Time Step)의 수를 나타낸다. 이러한 보너스는 계획 과정에서 오랫동안 선택되지 않은 상태-행동 쌍의 매력도를 증가시키며, 실제 환경 상호작용 과정에서 해당 행동의 선택을 간접적으로 유도한다.

기존 Dyna-Q+ 구현은 이전에 방문한 상태에서 아직 실행되지 않은 행동에 대해서도 계획을 수행할 수 있도록 한다. 이러한 행동은 초기 단계에서 환경 보상이 0이며 동일한 상태로 복귀하는 상태 전이(Self-Transition)로 모델링할 수 있다. 탐색 보너스와 결합된 이러한 초기화 방식(Initialization Method)은 에이전트가 아직 탐색되지 않은 대안(Unexplored Alternative)을 조사하도록 유도한다. 탐색 보너스는 관측된 환경 보상을 직접 수정하는 대신 모의 계획 보상(Simulated Planning Reward)에 적용된다.

우선순위 스위핑(Prioritized Sweeping)은 균등 무작위 모델 샘플링(Uniformly Random Model Sampling)을 상태-행동 쌍의 우선순위 기반 선택(Priority-Based Selection)으로 대체함으로써 계획 효율성(Planning Efficiency)을 개선한다. 이전에 경험한 모든 상태 전이에 동일한 계산 자원을 할당하는 대신, 알고리즘은 추정 가치의 상당한 변화와 관련된 상태 전이에 계획 갱신을 집중한다. 이러한 메커니즘은 학습된 모델 전체에 걸쳐 중요한 보상 정보의 전파를 가속할 수 있다.

상태-행동 쌍에 할당되는 우선순위(Priority)는 일반적으로 절대 시간차 오차(Absolute Temporal Difference Error)를 사용하여 계산하며, P(s, a) = \|r + γ maxₐ′ Q(s′, a′) − Q(s, a)\|로 표현된다. 사전에 정의된 임계값(Threshold)을 초과하는 우선순위를 가진 상태-행동 쌍은 우선순위 큐(Priority Queue)에 삽입된다. 계획 과정에서 알고리즘은 높은 우선순위를 가진 항목을 먼저 처리함으로써 잠재적으로 중요한 행동 가치 보정(Action-Value Correction)에 계산 자원(Computational Resource)을 집중한다.

우선순위 스위핑은 특정 후속 상태로 이어지는 이전에 경험한 상태-행동 쌍을 식별하기 위해 선행 상태 관계(Predecessor Relationship)도 유지한다. 행동 가치 갱신으로 인해 특정 상태의 추정 가치가 변화하면 알고리즘은 해당 상태의 선행 상태-행동 쌍(Predecessor State-Action Pair)을 조사하고 각각의 우선순위를 다시 계산한다. 이러한 역방향 전파 메커니즘(Backward Propagation Mechanism)은 학습된 환경 모델의 상호 연결된 영역 전체에 걸쳐 중요한 가치 변화를 효율적으로 분배한다.

Dyna-Q, Dyna-Q+, 우선순위 스위핑은 통합 계획 및 학습(Integrated Planning and Learning)의 서로 다른 측면을 해결한다. Dyna-Q는 실제 경험과 모의 경험을 결합하기 위한 일반적인 아키텍처를 제공하고, Dyna-Q+는 탐색 및 환경 변화에 대한 적응(Adaptation)을 개선하며, 우선순위 스위핑은 계획 자원(Planning Resource)의 할당을 최적화한다. 이러한 메커니즘은 계획의 효과가 모델 정확도(Model Accuracy), 탐색 전략(Exploration Strategy), 갱신 스케줄링(Update Scheduling)에 따라 달라진다는 것을 보여준다.

4×4 및 8×8 격자 구조로 구성된 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)은 이러한 알고리즘을 기존 Q-학습과 비교하기 위한 유용한 플랫폼을 제공한다. 장애물이나 탐색 경로를 변경하는 추가적인 통제 실험(Controlled Experiment)을 통해 환경 변화에 대한 적응 능력을 평가할 수 있다. 관련 평가 지표에는 목표 도달 성공률(Goal-Reaching Success Rate), 환경 상호작용 횟수(Environmental Interaction Count), 계획 갱신 횟수(Planning Update Count), 계산 시간(Computational Time), 환경 변화 이후의 복구 속도(Recovery Speed)가 포함된다.

이러한 알고리즘을 구현하기 위해서는 Q-테이블, 환경 모델(Environmental Model), 탐색 타임스탬프(Exploration Timestamp), 선행 상태 관계, 우선순위 큐를 신중하게 관리해야 한다. 실제 종료 상태 전이(Genuine Terminal Transition)는 이후의 가치(Continuation Value)를 제외해야 하며, 외부 시간 제한에 의한 중단(External Time-Limit Truncation)은 일반적으로 적절한 부트스트래핑 가치(Bootstrap Value)를 유지해야 한다. 모의 상태 전이는 일관되지 않은 계획 목표값(Planning Target)이 발생하지 않도록 학습된 환경의 종료 특성(Termination Characteristics)을 유지해야 한다.

Dyna-Q와 그 확장 알고리즘은 학습된 환경 지식(Learned Environmental Knowledge)이 직접적인 경험을 넘어 정책 개선(Policy Improvement)을 지원할 수 있는 방법을 보여줌으로써 모델 기반 강화학습(Model-Based Reinforcement Learning)을 위한 중요한 기반을 확립한다. 이러한 알고리즘의 테이블 기반 구현(Tabular Implementation)은 함수 근사(Function Approximation), 예측 동역학 모델(Predictive Dynamics Model), 더욱 발전된 계획 아키텍처(Advanced Planning Architecture)를 도입하기에 앞서 모델 정확도, 계획 효율성, 탐색, 적응 특성을 분석하기 위한 투명한 메커니즘을 제공한다.

## 05.08 On Policy vs Off Policy Deep Dive

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

온폴리시 학습(On-Policy Learning)과 오프폴리시 학습(Off-Policy Learning)은 강화학습(Reinforcement Learning)의 두 가지 기본적인 접근 방식으로, 경험을 생성하는 정책과 평가 또는 최적화의 대상이 되는 정책 사이의 관계에 따라 구분된다. 이러한 차이를 이해하는 것은 시간차 제어 알고리즘(Temporal Difference Control Algorithm)을 분석하고, 탐색 전략(Exploration Strategy)을 설계하며, 수렴 특성(Convergence Behavior)을 해석하고, 이전에 수집된 경험이 정책 개선(Policy Improvement)을 지원하는 방법을 결정하는 데 필수적이다.

일반적으로 b로 표기되는 행동 정책(Behavior Policy)은 환경 상호작용 과정에서 에이전트가 실행하는 행동을 결정한다. π로 표기되는 목표 정책(Target Policy)은 가치 함수(Value Function)의 추정 또는 최적화 대상이 되는 행동 전략(Behavioral Strategy)을 정의한다. 온폴리시 학습은 이러한 두 정책 사이의 일관성을 유지하는 반면, 오프폴리시 학습은 두 정책이 서로 다를 수 있도록 허용한다. 이러한 분리는 학습 목표값(Learning Target), 통계적 특성(Statistical Property), 경험 활용(Experience Utilization)에 영향을 미친다.

온폴리시 학습은 학습 경험(Training Experience)을 생성하는 정책과 동일한 정책을 평가하고 개선한다. 에이전트가 환경과 상호작용하는 과정에서 행동 가치 추정값(Action-Value Estimate)은 탐색적 의사결정(Exploratory Decision)을 포함한 실제 행동 전략의 결과를 반영한다. 이후 정책 개선은 해당 전략을 수정하며, 경험 수집(Experience Collection), 가치 추정(Value Estimation), 행동 적응(Behavioral Adaptation) 사이의 반복적인 관계를 확립한다.

SARSA는 온폴리시 시간차 제어(On-Policy Temporal Difference Control)의 대표적인 사례를 제공한다. 학습 목표값은 Rₜ₊₁ + γQ(Sₜ₊₁, Aₜ₊₁)로 표현되며, 여기서 후속 행동(Successor Action)은 현재 행동 정책에 따라 선택된다. 목표값이 실제로 선택된 행동을 반영하기 때문에 SARSA는 모든 미래 의사결정이 순수한 탐욕적 전략(Purely Greedy Strategy)을 따를 것이라고 가정하는 대신, 지속적인 탐색을 반영하는 반환값(Return)을 추정한다.

오프폴리시 학습은 경험 생성(Experience Generation)을 정책 평가(Policy Evaluation) 또는 정책 최적화(Policy Optimization)로부터 분리한다. 에이전트는 탐색적 행동 정책(Exploratory Behavior Policy)을 사용하여 경험을 수집하면서 서로 다른 목표 정책의 가치를 학습할 수 있다. 이러한 유연성은 사용 가능한 경험이 목표 정책을 충분히 지원한다는 조건에서 과거 궤적(Historical Trajectory), 대체 행동 전략(Alternative Behavioral Strategy), 시연(Demonstration), 이전에 수집된 상태 전이로부터 학습할 수 있도록 한다.

Q-학습(Q-Learning)은 오프폴리시 시간차 제어(Off-Policy Temporal Difference Control)의 기본적인 사례를 제공한다. 학습 목표값은 Rₜ₊₁ + γ maxₐ Q(Sₜ₊₁, a)로 표현되며, 후속 상태(Successor State)에서 탐욕적 행동 선택(Greedy Action Selection)이 이루어진다고 가정한다. 행동 정책이 탐색적 행동(Exploratory Action)을 실행하더라도 학습 목표값은 가장 높은 추정 이후 가치(Best Estimated Continuation)를 평가한다. 이러한 차이는 Q-학습이 지속적인 탐색 행동과 독립적으로 최적 행동 가치(Optimal Action Value)를 추정할 수 있도록 한다.

이러한 차이의 실질적인 결과는 위험 구역(Hazardous Region)이 포함된 경로 탐색 환경(Navigation Environment)에서 명확하게 나타난다. SARSA는 간헐적인 탐색적 행동에도 효과적인 경로를 선호할 수 있는 반면, Q-학습은 탐욕적 실행(Greedy Execution) 조건에서 최적인 더 짧은 경로를 식별할 수 있다. 그러나 두 접근 방식 모두 본질적으로 운영 안전성(Operational Safety)을 보장하지 않으며, 상대적인 성능은 보상 설계(Reward Design), 환경 동역학(Environmental Dynamics), 탐색 일정(Exploration Schedule)에 따라 달라진다.

기대 SARSA(Expected SARSA)는 온폴리시 학습과 오프폴리시 학습의 구분이 알고리즘의 명칭 자체가 아니라 정책 사이의 관계(Policy Relationship)에 따라 결정된다는 것을 보여준다. 학습 목표값은 후속 행동 가치의 기댓값(Expected Successor Action Value)인 Σₐ π(a\|s′)Q(s′, a)를 사용한다. 목표 정책과 행동 정책이 동일한 경우 기대 SARSA는 온폴리시 방식으로 동작한다. 목표 정책이 행동 정책과 다른 경우에는 해당 기댓값을 사용하여 오프폴리시 학습을 수행할 수 있다.

다단계 학습(Multi-Step Learning)은 관측된 반환값이 행동 정책에 의해 생성된 일련의 행동에 의존하기 때문에 추가적인 복잡성을 발생시킨다. N단계 SARSA(N-Step SARSA)는 온폴리시 학습 목적(On-Policy Learning Objective)과 일치하는 궤적을 직접 반영한다. 반면 보정되지 않은 N단계 Q-학습(Uncorrected N-Step Q-Learning)은 탐욕적 목표 정책과 일치하지 않는 중간 단계의 탐색적 행동을 반영할 수 있다. 이로 인해 마지막 부트스트래핑 가치(Bootstrap Value)를 최대화하는 것만으로는 제거할 수 없는 편향(Bias)이 발생한다.

중요도 샘플링(Importance Sampling)은 행동 정책과 목표 정책 사이의 불일치를 보정하기 위한 통계적 메커니즘(Statistical Mechanism)을 제공한다. 확률 비율(Probability Ratio)인 π(a\|s)/b(a\|s)는 목표 정책에서 해당 행동이 선택될 가능성에 따라 샘플링된 행동의 기여도를 조정한다. 목표 정책에서 선택 가능한 모든 행동이 행동 정책에서도 양의 선택 확률(Positive Probability)을 가진다는 조건에서 이러한 확률 비율의 곱은 다단계 궤적 분포(Multi-Step Trajectory Distribution)를 보정할 수 있다.

중요도 샘플링은 정책 불일치(Policy Mismatch)를 보정할 수 있지만, 확률 비율이 커지거나 긴 궤적에 걸쳐 누적되는 경우 상당한 분산(Variance)을 발생시킬 수 있다. 트리 백업(Tree Backup)과 리트레이스(Retrace)를 포함하는 대안적 접근 방식은 이러한 문제를 관리하기 위해 목표 정책의 기댓값(Target-Policy Expectation) 또는 절단된 중요도 가중치(Truncated Importance Weight)를 사용한다. 이러한 방법은 통계적 보정(Statistical Correction), 학습 안정성(Learning Stability), 오프폴리시 경험의 효율적인 활용 사이의 상충 관계(Trade-Off)를 보여준다.

적격성 추적(Eligibility Trace)은 시간적 기여도 할당(Temporal Credit Assignment)에서 정책 일관성(Policy Consistency)의 중요성을 추가적으로 보여준다. 온폴리시 SARSA(λ)는 감쇠하는 추적값(Decaying Trace)을 사용하여 최근에 방문한 상태-행동 쌍에 시간차 오차(Temporal Difference Error)를 분배한다. 오프폴리시 추적 기반 방법(Off-Policy Trace-Based Method)은 목표 정책과 일치하지 않는 탐색적 행동이 부적절한 갱신을 발생시키는 것을 방지하기 위한 추가적인 메커니즘을 요구한다. 예를 들어 왓킨스 Q(λ)(Watkins\'s Q(λ))는 비탐욕적 행동(Non-Greedy Action)이 선택되면 추적값을 초기화한다.

온폴리시 알고리즘과 오프폴리시 알고리즘의 수렴 특성(Convergence Property)은 수학적 가정(Mathematical Assumption)과 구현 조건(Implementation Condition)에 따라 달라진다. 테이블 기반 SARSA(Tabular SARSA)는 적절한 학습률(Learning Rate)과 극한에서 탐욕적으로 변화하는 탐색(Greedy-in-the-Limit Exploration) 조건에서 최적 행동 가치로 수렴할 수 있다. 테이블 기반 Q-학습(Tabular Q-Learning)은 행동 정책이 지속적으로 탐색적 특성을 유지하더라도 충분한 상태-행동 방문(State-Action Visitation)과 적절한 확률적 근사 조건(Stochastic Approximation Condition)에서 수렴할 수 있다.

경험 재사용(Experience Reuse)은 오프폴리시 학습의 주요한 실질적 장점을 나타낸다. 이전에 수집된 상태 전이는 행동 정책이 변경된 이후에도 추가적인 학습 갱신을 지원할 수 있다. Dyna-Q는 실제 경험과 학습된 환경 모델(Learned Environmental Model)에 의해 생성된 모의 상태 전이(Simulated Transition)를 결합함으로써 이러한 원리를 보여준다. 그러나 경험 재사용은 불충분한 탐색 범위(Insufficient Coverage), 부정확한 모델(Inaccurate Model), 변화하는 환경 동역학(Changing Environmental Dynamics)과 관련된 문제를 제거하지는 않는다.

4×4 및 8×8 격자 구조로 구성된 결정론적 프로즌레이크 환경(Deterministic FrozenLake Environment)을 이용한 비교 실험(Comparative Experiment)은 SARSA, Q-학습, 기대 SARSA 및 각각의 다단계 확장 알고리즘(Multi-Step Extension)을 평가할 수 있다. 탐색 정책에서의 학습 성능(Training Performance)은 탐욕적 정책에서의 평가 성능(Evaluation Performance)과 구분되어야 한다. 일관된 상호작용 예산(Interaction Budget), 난수 시드(Random Seed), 보상 구성(Reward Configuration), 동적 계획법(Dynamic Programming)의 기준값(Reference Value)은 의미 있는 비교를 지원한다.

테이블 기반 표현(Tabular Representation)에서 함수 근사(Function Approximation)로의 전환은 추가적인 문제를 발생시키며, 특히 오프폴리시 학습, 부트스트래핑(Bootstrapping), 함수 근사가 결합될 때 이러한 문제가 두드러진다. 이러한 세 가지 요소의 결합은 치명적인 삼요소(Deadly Triad)라고 불리며, 불안정하거나 발산하는 가치 추정값(Unstable or Divergent Value Estimate)을 발생시킬 수 있다. 따라서 행동 정책과 목표 정책 사이의 차이를 이해하는 것은 이후 선형 근사(Linear Approximation)와 심층 강화학습(Deep Reinforcement Learning)으로 발전하기 위한 필수적인 기반을 확립한다.
