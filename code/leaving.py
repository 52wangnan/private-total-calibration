"""Who requests erasure. Every rule returns one probability per record. People who have died cannot request
erasure, and the average over the living equals the given share.

o is the outcome on which erasure depends: an affair (Survey), three or more visits a year (RAND), or
discharge to a care facility (ICU data sets). x is the severity (low marriage rating, disease index, SOFA
score or predicted risk of death) in standard units, cut to [-2, 2], and v a second stored covariate (years
married, position of the number of visits within its class, or age), treated in the same way. t is the
treatment or group, u a variable that was not stored."""
import numpy as np

# Share of people who opted out of health data sharing in England at the end of June 2021, in percent (Tazare
# et al. 2024), by age and sex.
AGE_LIMITS = [10, 20, 30, 40, 50, 60, 70, 80, 90]
BY_AGE = np.array([1.38, 2.83, 5.70, 6.37, 6.04, 5.82, 5.77, 5.48, 4.18, 2.77])
FEMALE, MALE = 5.53, 4.41
ln = np.log


def order(x):
    """Position of every record in the order of x, from 0 to 1; equal values are ordered at random with a
    fixed seed."""
    return np.argsort(np.lexsort((np.random.default_rng(0).random(len(x)), x)))/(len(x)-1)


RULES = {"moderate": lambda o, t, x, u, v: ln(1.6)*o+ln(1.6)*t+.3*x,                                  # the two main scenarios
         "strong": lambda o, t, x, u, v: ln(3)*o+ln(2)*t+ln(2)*o*t+.5*x+.5*o*x,
         "random": lambda o, t, x, u, v: 0*x,                                                          # single reasons
         "severity": lambda o, t, x, u, v: .8*x,
         "outcome": lambda o, t, x, u, v: ln(4)*o,
         "treatment and outcome": lambda o, t, x, u, v: ln(8)*o*t,
         "outcome and severity": lambda o, t, x, u, v: ln(3)*o+.5*x+.5*o*x,
         "outcome and two covariates": lambda o, t, x, u, v: ln(3)*o+.5*x+.5*o*x+.5*v+.5*o*v,
         "extremes": lambda o, t, x, u, v: ln(6)*(np.abs(order(x)-.5) > .3),
         "unstored": lambda o, t, x, u, v: ln(3)*u*o+ln(2)*u,
         "strong and unstored": lambda o, t, x, u, v: ln(3)*o+ln(2)*t+ln(2)*o*t+.5*x+.5*o*x+ln(3)*u*o+ln(2)*u}


# the 15% scenario with an additional reason that was not expected
def scaled(s, alive, share):
    lo, hi = -25., 25.
    for _ in range(60):
        a = (lo+hi)/2
        lo, hi = (a, hi) if (1/(1+np.exp(-a-s[alive]))).mean() < share else (lo, a)
    return alive/(1+np.exp(-a-s))


def probabilities(study, rule, share, strength=1.):
    R = study.R
    alive = R["alive"] > .5
    standard = lambda x: np.clip((x-x.mean())/max(x.std(), 1e-9), -2, 2)
    # RAND: people whose participation ended early
    if rule == "recorded":
        return study.left_early*1.
    if rule == "age and sex":
        D = study.table
        age = D["age"].values if "age" in D else D["xage"].values
        female = (D["female"].values if "female" in D else 1-D["male"].values if "male" in D
            else np.ones(len(D)))
        p = BY_AGE[np.digitize(age, AGE_LIMITS)]*np.where(female == 1, FEMALE, MALE)
        return alive*p/p[alive].mean()*share
    return scaled(RULES[rule](R["o"], R["t"], standard(study.severity), R["u"], standard(study.second))
        *strength, alive, share)


def in_waves(study, rule, step, number):
    """Probability of an erasure before the first round and up to each of a number of rounds. In every round
    the remaining people request erasure by the rule, and a further share step of the living does so, so that
    the differences between the erased people and the others accumulate."""
    R = study.R
    alive = R["alive"] > .5
    standard = lambda x: np.clip((x-x.mean())/max(x.std(), 1e-9), -2, 2)
    s = RULES[rule](R["o"], R["t"], standard(study.severity), R["u"], standard(study.second))
    stay = alive*1.
    Q = [np.zeros(len(alive))]
    for _ in range(number):
        lo, hi = -30., 30.
        for _ in range(60):
            a = (lo+hi)/2
            lo, hi = (a, hi) if (stay[alive]/(1+np.exp(-a-s[alive]))).mean() < step else (lo, a)
        stay = stay*(1-1/(1+np.exp(-a-s)))
        Q.append(alive-stay)
    return Q
