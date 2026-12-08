#include "../cmb.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(const bool cond, const char* const msg) {
	if (!cond) {
		throw std::runtime_error(msg);
	}
}
}  // namespace

auto main() -> int {
	try {
		using cmb::ComputationPrecision;
		using cmb::SolutionPrecision;
		using Eigen::MatrixXd;
		using Eigen::VectorXd;

		// 1. Generic non-degenerate 3D simplex: must succeed in double without exact fallback.
		{
			const MatrixXd X{
				{0.0, 1.0, 0.2, 0.3},
				{0.0, 0.1, 1.2, 0.4},
				{0.0, 0.2, 0.3, 1.1}
			};
			bool fell_back                  = true;
			auto [c_fast, r2_fast, ok_fast] = cmb::miniball<
				SolutionPrecision::DOUBLE,
				ComputationPrecision::DOUBLE_WITH_FALLBACK>(X, &fell_back);
			auto [c_exact, r2_exact, ok_exact] =
				cmb::miniball<SolutionPrecision::DOUBLE, ComputationPrecision::EXACT>(X);
			require(ok_fast && ok_exact, "Generic 3D simplex miniball must succeed.");
			require(!fell_back, "Generic 3D simplex should solve purely in double.");
			require((c_fast - c_exact).norm() < 1e-12, "Generic 3D centre mismatch.");
			require(std::abs(r2_fast - r2_exact) < 1e-12, "Generic 3D radius mismatch.");
		}

		// 2. Far-from-origin shifted simplex: setup_equations translates by p0, avoiding
		// cancellation.
		{
			const VectorXd shift{
				{1e5, -2e5, 3e5}
			};
			const MatrixXd X_base{
				{0.0, 1.5, 0.3, 0.4},
				{0.0, 0.2, 1.4, 0.5},
				{0.0, 0.1, 0.2, 1.3}
			};
			const MatrixXd X                = X_base.colwise() + shift;
			bool           fell_back        = true;
			auto [c_fast, r2_fast, ok_fast] = cmb::miniball<
				SolutionPrecision::DOUBLE,
				ComputationPrecision::DOUBLE_WITH_FALLBACK>(X, &fell_back);
			auto [c_exact, r2_exact, ok_exact] =
				cmb::miniball<SolutionPrecision::DOUBLE, ComputationPrecision::EXACT>(X);
			require(ok_fast && ok_exact, "Shifted 3D simplex miniball must succeed.");
			require(!fell_back, "Far-from-origin generic simplex should solve purely in double.");
			require((c_fast - c_exact).norm() < 1e-9, "Shifted 3D centre mismatch.");
			require(std::abs(r2_fast - r2_exact) < 1e-11, "Shifted 3D radius mismatch.");
		}

		// 3. Exact co-spherical degenerate case: 4 points on the unit circle in 2D.
		//    The near-boundary Welzl certificate must trigger exact fallback and return the exact
		//    ball.
		{
			const MatrixXd X{
				{1.0, 0.0, -1.0,  0.0},
				{0.0, 1.0,  0.0, -1.0}
			};
			bool fell_back                  = false;
			auto [c_fast, r2_fast, ok_fast] = cmb::miniball<
				SolutionPrecision::DOUBLE,
				ComputationPrecision::DOUBLE_WITH_FALLBACK>(X, &fell_back);
			require(ok_fast, "Co-spherical 4-point circle must succeed.");
			require(fell_back, "Co-spherical 4-point circle should trigger exact fallback.");
			require(c_fast.norm() < 1e-15, "Co-spherical circle centre must be (0, 0).");
			require(std::abs(r2_fast - 1.0) < 1e-15, "Co-spherical circle sqRadius must be 1.");
		}

		// 4. Near-singular affine constraint: nearly parallel constraint rows must trigger
		// fallback.
		{
			const MatrixXd X{
				{0.0, 1.0, 0.5},
				{0.0, 0.0, 1.0}
			};
			const MatrixXd A{
				{1.0,   0.0},
				{1.0, 1e-10}
			};
			const VectorXd b{{0.5}, {0.5 + 0.5e-10}};
			bool           fell_back        = false;
			auto [c_fast, r2_fast, ok_fast] = cmb::constrained_miniball<
				SolutionPrecision::DOUBLE,
				ComputationPrecision::DOUBLE_WITH_FALLBACK>(X, A, b, &fell_back);
			auto [c_exact, r2_exact, ok_exact] =
				cmb::constrained_miniball<SolutionPrecision::DOUBLE, ComputationPrecision::EXACT>(
					X,
					A,
					b
				);
			require(ok_fast && ok_exact, "Ill-conditioned affine constraint must succeed.");
			require(fell_back, "Ill-conditioned affine constraint should trigger exact fallback.");
			require((c_fast - c_exact).norm() < 1e-12, "Ill-conditioned centre mismatch.");
			require(std::abs(r2_fast - r2_exact) < 1e-12, "Ill-conditioned radius mismatch.");
		}

		// 5. Generic constrained miniball with reusable TypeConverter: must solve purely in double.
		{
			const MatrixXd X{
				{1.0, 2.0, 3.0,  2.0},
				{4.0, 3.0, 1.0, -2.0}
			};
			const auto [A, b] =
				cmb::utility::equidistant_subspace(X(Eigen::indexing::all, std::vector<int>{2, 3}));
			cmb::utility::TypeConverter<cmb::SolutionExactType, double> conv;
			bool                                                        fell_back = true;
			auto [c_fast, r2_fast, ok_fast] = cmb::constrained_miniball<
				SolutionPrecision::DOUBLE,
				ComputationPrecision::DOUBLE_WITH_FALLBACK>(X, A, b, &fell_back, &conv);
			require(ok_fast, "Generic constrained miniball must succeed.");
			require(
				!fell_back,
				"Well-conditioned constrained miniball should solve purely in double."
			);
			require(
				(c_fast -
				 VectorXd{
					 {-0.2, 0.4}
			})
						.norm() < 1e-12,
				"Constrained centre mismatch."
			);
			require(std::abs(r2_fast - 14.4) < 1e-12, "Constrained sqRadius mismatch.");
		}

		std::cout << "double_fallback tests passed.\n";
		return 0;
	} catch (const std::exception& e) {
		std::cerr << "FAILED: " << e.what() << '\n';
		return 1;
	}
}
