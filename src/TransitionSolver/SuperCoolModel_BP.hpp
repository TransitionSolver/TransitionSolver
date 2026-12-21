#ifndef TRANSITION_SOLVER_SUPERCOOLMODEL_BP_HPP_
#define TRANSITION_SOLVER_SUPERCOOLMODEL_BP_HPP_

#include <vector>
#include "supercool_model.hpp"

namespace EffectivePotential {

class SuperCoolModel_BP : public SuperCoolModel {
public:
  explicit SuperCoolModel_BP(const std::vector<double> &point) : SuperCoolModel(point) {
    set_daisy_method(DaisyMethod::Parwani);
    set_xi(0);
    set_bUseBoltzmannSuppression(true);
  }
};

}  // namespace EffectivePotential

#endif  // TRANSITION_SOLVER_SUPERCOOLMODEL_BP_HPP_
