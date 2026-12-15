/-!
# Frequency-localized divisor-sum method

The active direct-frequency architecture is collected under
`DirichletDivisor.FrequencyLocalized`. It keeps the exact Riesz/Bernoulli reduction,
frequency-first regrouping, low-side cost, and smooth high-band Poisson kernel together.
-/

import DirichletDivisor.FrequencyLocalized.FsDecayNeg
import DirichletDivisor.FrequencyLocalized.BandKernel
import DirichletDivisor.FrequencyLocalized.BandPoisson
import DirichletDivisor.FrequencyLocalized.BandWeight
import DirichletDivisor.FrequencyLocalized.Hyperbola
import DirichletDivisor.FrequencyLocalized.FourierB2
import DirichletDivisor.FrequencyLocalized.BoxSplineFourier
import DirichletDivisor.FrequencyLocalized.OscRegroup
import DirichletDivisor.FrequencyLocalized.CorrWindow
import DirichletDivisor.FrequencyLocalized.Exponents
import DirichletDivisor.FrequencyLocalized.Costs
import DirichletDivisor.FrequencyLocalized.CostPlan
import DirichletDivisor.FrequencyLocalized.CubicBalance
import DirichletDivisor.FrequencyLocalized.LowSide
