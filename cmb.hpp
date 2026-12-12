/*
        This file is part of ConstrainedMiniball.

        ConstrainedMiniball: Smallest Enclosing Ball with Affine Constraints.
        Based on: E. Welzl, “Smallest enclosing disks (balls and ellipsoids),”
        in New Results and New Trends in Computer Science, H. Maurer, Ed.,
        in Lecture Notes in Computer Science. Berlin, Heidelberg: Springer,
        1991, pp. 359–370. doi: 10.1007/BFb0038202.

        Project homepage: http://github.com/abhinavnatarajan/ConstrainedMiniball

        Copyright (c) 2023 Abhinav Natarajan

        Contributors:
        Abhinav Natarajan

        Licensing:
        ConstrainedMiniball is released under the GNU General Public
   License
        ("GPL").

        GNU Lesser General Public License ("GPL") copyright permissions
   statement:
        **************************************************************************
        This program is free software: you can redistribute it and/or modify
        it under the terms of the GNU General Public License as published
   by the Free Software Foundation, either version 3 of the License, or (at your
   option) any later version.

        This program is distributed in the hope that it will be useful,
        but WITHOUT ANY WARRANTY; without even the implied warranty of
        MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
        GNU General Public License for more details.

        You should have received a copy of the GNU General Public License
        along with this program. If not, see <http://www.gnu.org/licenses/>.
*/
#pragma once
#ifndef CMB_HPP
	#define CMB_HPP

	#include <algorithm>
	#include <cmath>
	#include <cstdint>
	#include <cstdio>
	#include <numeric>
	#include <random>
	#include <ranges>
	#include <tuple>
	#include <vector>

	#include <CGAL/Mpzf.h>
	#include <CGAL/QP_functions.h>
	#include <CGAL/QP_models.h>

	#include <Eigen/Dense>

namespace cmb {
using SolutionExactType = CGAL::Quotient<CGAL::Mpzf>;  // exact rational numbers

enum class SolutionPrecision : std::uint8_t {
	EXACT,  // exact rational numbers
	DOUBLE  // C++ doubles
};

enum class ComputationPrecision : std::uint8_t {
	EXACT,                // internal CGAL::Mpzf + CGAL exact QP solver
	DOUBLE_WITH_FALLBACK  // fast IEEE-754 double + Eigen SVD with exact fallback
};

template <SolutionPrecision S>
using SolutionType = std::conditional_t<S == SolutionPrecision::EXACT, SolutionExactType, double>;

namespace detail {

using CGAL::Mpzf;  // exact floats
using std::tuple, std::max, std::vector, Eigen::MatrixBase, Eigen::Matrix, Eigen::Vector,
	Eigen::MatrixXd, Eigen::VectorXd, Eigen::Index, std::same_as;

template <class Real_t, const int Rows = Eigen::Dynamic, const int Cols = Eigen::Dynamic>
using RealMatrix = Matrix<Real_t, Rows, Cols>;

template <class Real_t, const int Rows = Eigen::Dynamic>
using RealVector = RealMatrix<Real_t, Rows, 1>;

template <class Derived>
concept MatrixExpr = requires { typename MatrixBase<Derived>; };

template <class Derived>
concept VectorExpr = requires { typename MatrixBase<Derived>; } && Derived::ColsAtCompileTime == 1;

template <class Derived, class Real_t>
concept RealMatrixExpr = MatrixExpr<Derived> && same_as<typename Derived::Scalar, Real_t>;

template <class Derived, class Real_t>
concept RealVectorExpr = VectorExpr<Derived> && same_as<typename Derived::Scalar, Real_t>;

template <class T, class S>
concept CanMultiply =
	MatrixExpr<T> && MatrixExpr<S> &&
	(T::ColsAtCompileTime == S::RowsAtCompileTime || T::ColsAtCompileTime == Eigen::Dynamic ||
	 S::RowsAtCompileTime == Eigen::Dynamic) &&
	same_as<typename T::Scalar, typename S::Scalar>;

using QuadraticProgram         = CGAL::Quadratic_program<Mpzf>;
using QuadraticProgramSolution = CGAL::Quadratic_program_solution<Mpzf>;

// Solve the equality-constrained minimum-norm problem
//     min_c ||c||_2^2  subject to  L * c = r
// in IEEE-754 double precision using row-equilibrated thin JacobiSVD.
//
// Returns {c, true} only when all numerical certificates pass:
//   1. No non-zero singular value falls inside the rank-ambiguity / ill-conditioning
//      band (s_max * zero_sv_ratio, s_max * min_kept_sv_ratio], which corresponds to
//      condition numbers above 1e7 or ambiguous numerical rank.
//   2. The row-equilibrated residual ||L_scaled * c - r_scaled||_2 satisfies the
//      relative tolerance check, confirming that the equality constraints are consistent.
//   3. All entries of c are finite.
// If any certificate fails, returns {Zero, false} so the caller falls back to exact arithmetic.
inline auto solve_min_norm_double(const MatrixXd& L, const VectorXd& r) -> tuple<VectorXd, bool> {
	constexpr double zero_sv_ratio     = 1e-13;
	constexpr double min_kept_sv_ratio = 1e-7;
	constexpr double residual_rel_tol  = 1e-10;
	constexpr double residual_abs_pad  = 1e-15;

	const Index num_rows = L.rows();
	const Index num_cols = L.cols();
	VectorXd    zero_sol = VectorXd::Zero(num_cols);

	if (num_rows == 1) {
		const double row_norm = L.row(0).norm();
		const double rhs_raw  = r(0);
		if (!std::isfinite(row_norm) || !std::isfinite(rhs_raw)) {
			return {zero_sol, false};
		}
		if (row_norm == 0.0) {
			return {zero_sol, rhs_raw == 0.0};
		}
		const auto     u0   = (L.row(0) / row_norm).eval();
		const double   rhs0 = rhs_raw / row_norm;
		const VectorXd c    = (rhs0 * u0.transpose()).eval();
		if (!std::isfinite(rhs0) || !c.allFinite()) {
			return {zero_sol, false};
		}
		const double res_norm = std::abs(u0.dot(c) - rhs0);
		const double scale    = c.norm() + std::abs(rhs0) + residual_abs_pad;
		if (!std::isfinite(res_norm) || res_norm > residual_rel_tol * scale) {
			return {zero_sol, false};
		}
		return {c, true};
	}

	if (num_rows == 2) {
		const double n0 = L.row(0).norm();
		const double n1 = L.row(1).norm();
		const double r0 = r(0);
		const double r1 = r(1);
		if (!std::isfinite(n0) || !std::isfinite(n1) || !std::isfinite(r0) || !std::isfinite(r1)) {
			return {zero_sol, false};
		}
		if (n0 > 0.0 && n1 > 0.0) {
			const auto   u0   = (L.row(0) / n0).eval();
			const auto   u1   = (L.row(1) / n1).eval();
			const double rhs0 = r0 / n0;
			const double rhs1 = r1 / n1;
			const double g01  = u0.dot(u1);
			if (std::isfinite(g01) && std::isfinite(rhs0) && std::isfinite(rhs1) &&
			    (1.0 - std::abs(g01)) >
			        (min_kept_sv_ratio * min_kept_sv_ratio) * (1.0 + std::abs(g01))) {
				const double   det  = (1.0 - g01) * (1.0 + g01);
				const double   lam0 = (rhs0 - g01 * rhs1) / det;
				const double   lam1 = (rhs1 - g01 * rhs0) / det;
				const VectorXd c    = (lam0 * u0.transpose() + lam1 * u1.transpose()).eval();
				if (!c.allFinite()) {
					return {zero_sol, false};
				}
				const double res_norm = std::hypot(u0.dot(c) - rhs0, u1.dot(c) - rhs1);
				const double scale =
					std::sqrt(2.0) * c.norm() + std::hypot(rhs0, rhs1) + residual_abs_pad;
				if (!std::isfinite(res_norm) || res_norm > residual_rel_tol * scale) {
					return {zero_sol, false};
				}
				return {c, true};
			}
		}
	}

	// Row-equilibrate L * c = r by dividing each nonzero row by its Euclidean norm.
	// Scaling rows by nonzero constants leaves both the feasible affine subspace
	// {c : L * c = r} and the minimum-norm solution argmin ||c||_2^2 unchanged, while
	// preventing artificial ill-conditioning when constraint rows have differing magnitudes.
	MatrixXd L_scaled(num_rows, num_cols);
	VectorXd r_scaled(num_rows);
	for (Index i = 0; i < num_rows; ++i) {
		const double row_norm = L.row(i).norm();
		if (!std::isfinite(row_norm) || !std::isfinite(r(i))) {
			return {zero_sol, false};
		}
		if (row_norm == 0.0) {
			if (r(i) != 0.0) {
				// Constraint 0 * c = nonzero is inconsistent.
				return {zero_sol, false};
			}
			L_scaled.row(i).setZero();
			r_scaled(i) = 0.0;
		} else {
			L_scaled.row(i) = L.row(i) / row_norm;
			r_scaled(i)     = r(i) / row_norm;
		}
	}

	const Eigen::JacobiSVD<MatrixXd, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(L_scaled);
	const auto& sv = svd.singularValues();
	if (sv.size() == 0 || sv(0) == 0.0) {
		// L_scaled is identically zero; the system is feasible iff r_scaled is zero.
		if (r_scaled.squaredNorm() > 0.0) {
			return {zero_sol, false};
		}
		return {zero_sol, true};
	}

	const double s_max = sv(0);
	if (!std::isfinite(s_max)) {
		return {zero_sol, false};
	}
	const double zero_cutoff = s_max * zero_sv_ratio;
	const double cond_cutoff = s_max * min_kept_sv_ratio;

	Index kept_rank = 0;
	for (Index i = 0; i < sv.size(); ++i) {
		const double s_i = sv(i);
		if (!std::isfinite(s_i)) {
			return {zero_sol, false};
		}
		if (s_i > cond_cutoff) {
			++kept_rank;
		} else if (s_i > zero_cutoff) {
			// Singular value lies in the grey zone between numerical zero and a
			// well-conditioned pivot; rank or conditioning cannot be certified in double.
			return {zero_sol, false};
		}
	}

	if (kept_rank == 0) {
		return {zero_sol, false};
	}

	const VectorXd u_t_r = svd.matrixU().leftCols(kept_rank).transpose() * r_scaled;
	const VectorXd c =
		svd.matrixV().leftCols(kept_rank) * (u_t_r.array() / sv.head(kept_rank).array()).matrix();
	if (!c.allFinite()) {
		return {zero_sol, false};
	}

	const double res_norm = (L_scaled * c - r_scaled).norm();
	const double scale    = L_scaled.norm() * c.norm() + r_scaled.norm() + residual_abs_pad;
	if (!std::isfinite(res_norm) || res_norm > residual_rel_tol * scale) {
		return {zero_sol, false};
	}
	return {c, true};
}

template <class Real_t>
	requires(same_as<Real_t, Mpzf> || same_as<Real_t, double>)
class ConstrainedMiniballSolver {
	static constexpr bool is_exact = same_as<Real_t, Mpzf>;
	using SolveValue_t             = std::conditional_t<is_exact, SolutionExactType, double>;

	RealMatrix<Real_t> m_A, m_points;  // not changed after construction
	Index              m_rank_A_ub, m_dim_points;
	RealVector<Real_t> m_b;
	RealMatrix<Real_t> m_lhs;
	RealVector<Real_t> m_rhs;
	vector<Index>      m_boundary_points;

	static constexpr double welzl_ambig_tol = 1e-9;
	static constexpr double post_res_tol    = 1e-10;
	static constexpr double post_enc_tol    = 1e-9;
	static constexpr double post_abs_pad    = 1e-15;

	// Add a constraint requiring the bounding ball to pass through point i.
	void add_point(Index i) {
		m_boundary_points.push_back(i);
	}

	// Remove the most recently added boundary point constraint.
	void remove_last_point() {
		m_boundary_points.pop_back();
	}

	// Return a lower bound on the dimension of the affine subspace defined by the constraints.
	// With high probability this function returns the actual subspace rank.
	[[nodiscard]]
	auto subspace_rank_lb() const -> Index {
		// The static_cast below is safe because m_boundary_points never exceeds the number of
		// points.
		return std::max(
			static_cast<Index>(0),
			m_dim_points - m_rank_A_ub -
				(static_cast<Index>(m_boundary_points.size()) - static_cast<Index>(1))
		);
	}

	// Build the linear constraint system m_lhs * c = m_rhs in coordinates translated by
	// p0 = m_points.col(m_boundary_points[0]) (when at least one boundary point is present).
	// Translating by p0 reduces the point-equidistance equations to
	//     (x_i - p0)^T * c = 0.5 * ||x_i - p0||_2^2,
	// avoiding squared-norm cancellation when the point cloud lies far from the origin.
	void setup_equations() {
		const Index num_linear_constraints = m_A.rows();
		const Index num_point_constraints =
			max(static_cast<Index>(m_boundary_points.size()) - 1, static_cast<Index>(0));
		const Index total_num_constraints = num_linear_constraints + num_point_constraints;
		assert(total_num_constraints > 0 && "Need at least one constraint");
		m_lhs.conservativeResize(total_num_constraints, m_dim_points);
		m_rhs.conservativeResize(total_num_constraints, Eigen::NoChange);
		m_lhs.topRows(m_A.rows()) = m_A;
		if (m_boundary_points.empty()) {
			m_rhs = m_b;
		} else {
			m_rhs.topRows(m_A.rows()) =
				m_b - m_A * m_points(Eigen::indexing::all, m_boundary_points[0]);
			if (num_point_constraints > 0) {
				// temp = X^T
				auto&& temp = m_points(Eigen::indexing::all, m_boundary_points).transpose();
				m_lhs.bottomRows(num_point_constraints) =
					// [x_i - x_0]^T_{i > 0}
					temp.bottomRows(num_point_constraints).rowwise() - temp.row(0);
				m_rhs.bottomRows(num_point_constraints) =
					// [ 1/2 * |x_i - x_0|^2 ]_{i > 0}
					static_cast<Real_t>(0.5) *
					m_lhs.bottomRows(num_point_constraints).rowwise().squaredNorm();
			}
		}
	}

	// Computes the minimum circumball of the points in m_boundary_points whose centre lies
	// in the affine subspace defined by the constraints Ax = b.
	// We do not assume that the equidistance subspace of the boundary points
	// and the affine space defined by Ax = b are linearly independent, or even that A has full
	// rank.
	auto solve_intermediate() -> tuple<RealVector<SolveValue_t>, SolveValue_t, bool> {
		if constexpr (is_exact) {
			return solve_intermediate_exact();
		} else {
			return solve_intermediate_double();
		}
	}

	auto solve_intermediate_exact() -> tuple<RealVector<SolutionExactType>, SolutionExactType, bool>
		requires is_exact
	{
		// Translate the entire system by p0 (the first boundary point) to simplify the equations.
		RealVector<SolutionExactType> p0(m_points.rows());
		if (m_boundary_points.empty()) {
			// No boundary points, no translation.
			p0 = RealVector<SolutionExactType>::Zero(m_points.rows());
		} else {
			p0 = m_points(Eigen::indexing::all, m_boundary_points[0])
			         .template cast<SolutionExactType>();
		}

		if (m_A.rows() == 0 && m_boundary_points.size() <= 1) {
			// At most one boundary point and no linear constraints:
			// return sphere of radius 0 at p0.
			return tuple{p0, static_cast<SolutionExactType>(0.0), true};
		}
		setup_equations();
		if (m_lhs.rows() == 1) {
			const Mpzf denom = m_lhs.row(0).squaredNorm();
			if (denom != Mpzf(0)) {
				const SolutionExactType             lam(m_rhs(0), denom);
				const RealVector<SolutionExactType> c =
					(m_lhs.row(0).transpose().template cast<SolutionExactType>() * lam).eval();
				const SolutionExactType sqRadius =
					m_boundary_points.empty() ? SolutionExactType(0)
					                          : SolutionExactType(m_rhs(0) * m_rhs(0), denom);
				return tuple{(c + p0).eval(), sqRadius, true};
			}
		} else if (m_lhs.rows() == 2) {
			const Mpzf g00 = m_lhs.row(0).squaredNorm();
			const Mpzf g11 = m_lhs.row(1).squaredNorm();
			const Mpzf g01 = m_lhs.row(0).dot(m_lhs.row(1));
			const Mpzf det = g00 * g11 - g01 * g01;
			if (det != Mpzf(0)) {
				const Mpzf                          num0 = g11 * m_rhs(0) - g01 * m_rhs(1);
				const Mpzf                          num1 = g00 * m_rhs(1) - g01 * m_rhs(0);
				const SolutionExactType             lam0(num0, det);
				const SolutionExactType             lam1(num1, det);
				const RealVector<SolutionExactType> c =
					(m_lhs.row(0).transpose().template cast<SolutionExactType>() * lam0 +
					 m_lhs.row(1).transpose().template cast<SolutionExactType>() * lam1)
						.eval();
				const SolutionExactType sqRadius =
					m_boundary_points.empty()
				        ? SolutionExactType(0)
				        : SolutionExactType(num0 * m_rhs(0) + num1 * m_rhs(1), det);
				return tuple{(c + p0).eval(), sqRadius, true};
			}
		}
		QuadraticProgram qp(CGAL::EQUAL, false, Mpzf(0), false, Mpzf(0));
		// WARNING: COUNTER MIGHT OVERFLOW
		for (int i = 0; i < m_lhs.rows(); i++) {
			qp.set_b(i, m_rhs(i));
			// WARNING: COUNTER MIGHT OVERFLOW
			for (int j = 0; j < m_lhs.cols(); j++) {
				// Intentional transpose; see CGAL Quadratic_program API:
				// https://doc.cgal.org/latest/QP_solver/classCGAL_1_1Quadratic__program.html
				qp.set_a(j, i, m_lhs(i, j));
			}
		}
		// WARNING: COUNTER MIGHT OVERFLOW
		for (int j = 0; j < m_lhs.cols(); j++) {
			qp.set_d(j, j, 2);
		}
		QuadraticProgramSolution soln = CGAL::solve_quadratic_program(qp, Mpzf());
		const bool success            = soln.solves_quadratic_program(qp) && !soln.is_infeasible();
		assert(success && "QP solver failed");
		SolutionExactType sqRadius = 0.0;
		if (!m_boundary_points.empty()) {
			sqRadius = soln.objective_value();
		}
		RealVector<SolutionExactType> c(m_points.rows());
		for (auto [i, j] = tuple{soln.variable_values_begin(), c.begin()};
		     i != soln.variable_values_end();
		     i++, j++) {
			*j = *i;
		}
		return tuple{(c + p0).eval(), sqRadius, success};
	}

	auto solve_intermediate_double() -> tuple<VectorXd, double, bool>
		requires(!is_exact)
	{
		// Empty boundary set during Welzl base case:
		if (m_boundary_points.empty()) {
			if (m_points.cols() == 0) {
				// Empty point set: return minimum-norm point on Ax = b (or origin if
				// unconstrained).
				if (m_A.rows() == 0) {
					return tuple{VectorXd::Zero(m_dim_points), 0.0, true};
				}
				auto [centre, ok] = solve_min_norm_double(m_A, m_b);
				return tuple{std::move(centre), 0.0, ok};
			}
			// Return negative sqRadius sentinel (-1.0) so the first candidate point in
			// solve_iterative is added to m_boundary_points unambiguously rather than
			// triggering the near-boundary ambiguity check when the first point is the origin.
			return tuple{VectorXd::Zero(m_dim_points), -1.0, true};
		}

		const VectorXd p0 = m_points.col(m_boundary_points[0]);
		if (m_A.rows() == 0) {
			if (m_boundary_points.size() == 1) {
				return tuple{p0, 0.0, p0.allFinite()};
			}
			if (m_boundary_points.size() == 2) {
				// Closed-form fast path for an unconstrained two-point support.
				const VectorXd diff    = m_points.col(m_boundary_points[1]) - p0;
				const double   sq_norm = diff.squaredNorm();
				if (!std::isfinite(sq_norm)) {
					return tuple{p0, 0.0, false};
				}
				const VectorXd centre    = p0 + 0.5 * diff;
				const double   sq_radius = 0.25 * sq_norm;
				if (!centre.allFinite() || !std::isfinite(sq_radius)) {
					return tuple{p0, 0.0, false};
				}
				return tuple{centre, sq_radius, true};
			}
		}

		setup_equations();
		auto [c, ok] = solve_min_norm_double(m_lhs, m_rhs);
		if (!ok) {
			return tuple{p0, 0.0, false};
		}
		const VectorXd centre    = c + p0;
		const double   sq_radius = c.squaredNorm();
		if (!centre.allFinite() || !std::isfinite(sq_radius)) {
			return tuple{p0, 0.0, false};
		}
		return tuple{centre, sq_radius, true};
	}

	// Verify after solve_iterative completes in double precision that the centre satisfies
	// Ax = b within post_res_tol and that every input point lies inside the returned ball.
	[[nodiscard]]
	auto verify_double_solution(const VectorXd& centre, const double sq_radius) const -> bool
		requires(!is_exact)
	{
		if (!centre.allFinite() || !std::isfinite(sq_radius) || sq_radius < 0.0) {
			return false;
		}
		if (m_A.rows() > 0) {
			const double res_norm = (m_A * centre - m_b).norm();
			const double scale    = m_A.norm() * centre.norm() + m_b.norm() + post_abs_pad;
			if (!std::isfinite(res_norm) || res_norm > post_res_tol * scale) {
				return false;
			}
		}
		const double radius_limit = sq_radius * (1.0 + post_enc_tol) + post_abs_pad;
		for (Index col = 0; col < m_points.cols(); ++col) {
			const double d2 = (m_points.col(col) - centre).squaredNorm();
			if (!std::isfinite(d2) || d2 > radius_limit) {
				return false;
			}
		}
		return true;
	}

  public:
	// Initialise the solver with pre-evaluated points and affine constraint Ax = b.
	ConstrainedMiniballSolver(
		RealMatrix<Real_t> points,
		RealMatrix<Real_t> A,
		RealVector<Real_t> b
	) :
		m_points(std::move(points)),
		m_A(std::move(A)),
		m_b(std::move(b)) {
		assert(m_A.cols() == m_points.rows() && "A.cols() != points.rows()");
		assert(m_A.rows() == m_b.rows() && "A.rows() != b.rows()");
		m_boundary_points.reserve(static_cast<size_t>(m_points.rows()) + 1);
		m_rank_A_ub  = m_A.rows();
		m_dim_points = m_points.rows();
	}

	// Recursive Welzl solver (exact mode reference implementation).
	auto solve(vector<Index>& X_idx) -> tuple<RealVector<SolveValue_t>, SolveValue_t, bool>
		requires is_exact
	{
		if (X_idx.empty() || subspace_rank_lb() == 0) {
			return solve_intermediate();
		}
		const Index i = X_idx.back();
		X_idx.pop_back();
		auto&& [centre, sqRadius, success] = solve(X_idx);
		auto sqDistance = (m_points.col(i).template cast<SolveValue_t>() - centre).squaredNorm();
		if (sqDistance > sqRadius) {
			add_point(i);
			std::tie(centre, sqRadius, success) = solve(X_idx);
			remove_last_point();
		}
		X_idx.push_back(i);
		return tuple{centre, sqRadius, success};
	}

	// Non-recursive (iterative) Welzl solver.
	// Unrolls Welzl's recursion onto explicit vectors to avoid call-stack growth.
	// In double precision, aborts and returns success = false if any intermediate solve fails,
	// if a candidate point falls inside the near-boundary ambiguity band around the current
	// sphere, if floating-point cycling is detected, or if post-solve verification fails.
	auto solve_iterative(vector<Index>& X_idx)
		-> tuple<RealVector<SolveValue_t>, SolveValue_t, bool> {
		SolveValue_t             sqRadius = 0.0;
		SolveValue_t             sqDistance;
		RealVector<SolveValue_t> centre;
		bool                     success = false;
		vector<Index>            i_vec;
		vector<char>             instructions_stack;
		i_vec.reserve(X_idx.size() + 1);
		instructions_stack.reserve(X_idx.size() + 1);

		const size_t max_iterations =
			std::max<size_t>(4096, 256 * static_cast<size_t>(m_points.cols() + 1));
		size_t iterations = 0;

		instructions_stack.push_back(0);
		while (!instructions_stack.empty()) {
			if constexpr (!is_exact) {
				if (++iterations > max_iterations) {
					return tuple{centre, sqRadius, false};
				}
			}
			const auto instruction = instructions_stack.back();
			instructions_stack.pop_back();

			switch (instruction) {
				case 0 : {
					if (X_idx.empty() || subspace_rank_lb() == 0) {
						std::tie(centre, sqRadius, success) = solve_intermediate();
						if constexpr (!is_exact) {
							if (!success) {
								return tuple{centre, sqRadius, false};
							}
						}
						break;
					}
					i_vec.push_back(X_idx.back());
					X_idx.pop_back();
					instructions_stack.push_back(1);
					instructions_stack.push_back(0);
					break;
				}
				case 1 : {
					if constexpr (!is_exact) {
						if (sqRadius < 0.0) {
							// Empty-ball sentinel: unconditionally add the first point to the
							// boundary support.
							add_point(i_vec.back());
							instructions_stack.push_back(2);
							instructions_stack.push_back(0);
							break;
						}
					}
					sqDistance = (m_points.col(i_vec.back()).template cast<SolveValue_t>() - centre)
					                 .squaredNorm();
					if constexpr (!is_exact) {
						if (!std::isfinite(sqDistance)) {
							return tuple{centre, sqRadius, false};
						}
						const double scale = std::max({sqRadius, sqDistance, 1e-30});
						if (std::abs(sqDistance - sqRadius) <= welzl_ambig_tol * scale) {
							// Candidate point lies within the ambiguity band around the current
							// support sphere; abort so the caller falls back to exact arithmetic.
							return tuple{centre, sqRadius, false};
						}
					}
					if (sqDistance > sqRadius) {
						if constexpr (!is_exact) {
							if (static_cast<Index>(m_boundary_points.size()) >= m_dim_points + 1) {
								// A valid minimal support in R^d has at most d + 1 boundary points;
								// exceeding this bound indicates floating-point cycling.
								return tuple{centre, sqRadius, false};
							}
						}
						add_point(i_vec.back());
						instructions_stack.push_back(2);
						instructions_stack.push_back(0);
						break;
					}
					instructions_stack.push_back(3);
					break;
				}
				case 2 : {
					remove_last_point();
					instructions_stack.push_back(3);
					break;
				}
				case 3 : {
					X_idx.push_back(i_vec.back());
					i_vec.pop_back();
					break;
				}
				default :
					break;
			}
		}

		if constexpr (!is_exact) {
			if (!success || !verify_double_solution(centre, sqRadius)) {
				return tuple{centre, sqRadius, false};
			}
		}
		return tuple{centre, sqRadius, success};
	}
};
}  // namespace detail

namespace utility {

// NOLINTBEGIN(cppcoreguidelines-pro-bounds-array-to-pointer-decay)

template <typename From, typename To> class TypeConverter {};

template <typename T> class TypeConverter<T, T> {
  public:
	auto operator()(const T& x) -> T {
		return x;
	}
};

template <> class TypeConverter<SolutionExactType, double> {
	mpq_t m_numerator;
	mpq_t m_denominator;
	mpq_t m_value;

  public:
	TypeConverter() {  // NOLINT(cppcoreguidelines-pro-type-member-init)
		mpq_inits(m_numerator, m_denominator, m_value, NULL);
	}

	auto operator()(const SolutionExactType& x) -> double {
		return mpq_get_d(get_mpq_t(x));
	}

	auto get_mpq_t(const SolutionExactType& x) -> mpq_ptr {
		mpq_set_ui(m_numerator, 0, 1);
		mpq_set_ui(m_denominator, 0, 1);
		x.numerator().export_to_mpq_t(m_numerator);
		x.denominator().export_to_mpq_t(m_denominator);
		mpq_div(m_value, m_numerator, m_denominator);
		return m_value;
	}

	~TypeConverter() {
		mpq_clears(m_numerator, m_denominator, m_value, NULL);
	}

	TypeConverter(const TypeConverter&)  = delete;
	TypeConverter(TypeConverter&&)       = delete;
	void operator=(const TypeConverter&) = delete;
	void operator=(TypeConverter&&)      = delete;
};

template <> class TypeConverter<double, SolutionExactType> {
  public:
	auto operator()(const double& x) -> SolutionExactType {
		return {CGAL::Mpzf(x)};
	}
};

template <> class TypeConverter<CGAL::Mpzf, SolutionExactType> {
  public:
	auto operator()(const CGAL::Mpzf& x) -> SolutionExactType {
		return {x};
	}
};

// Useful for printing CGAL::Mpzf values exactly.
template <> class TypeConverter<CGAL::Mpzf, mpq_class> {
  public:
	auto operator()(const CGAL::Mpzf& x) -> mpq_class {
		return mpq_class(x);
	}
};

template <> class TypeConverter<CGAL::Mpzf, double> {
  public:
	auto operator()(const CGAL::Mpzf& x) -> double {
		return x.to_double();
	}
};

template <> class TypeConverter<double, CGAL::Mpzf> {
  public:
	auto operator()(const double& x) -> CGAL::Mpzf {
		return {x};
	}
};

// NOLINTEND(cppcoreguidelines-pro-bounds-array-to-pointer-decay)

template <detail::MatrixExpr T>
auto equidistant_subspace(const T& X) -> std::tuple<
	detail::RealMatrix<
		typename T::Scalar,
		(T::ColsAtCompileTime > 0 ? T::ColsAtCompileTime - 1 : Eigen::Dynamic),
		T::RowsAtCompileTime>,
	detail::RealVector<typename T::Scalar>> {
	using detail::RealMatrix;
	using detail::RealVector;
	using std::tuple;
	using Real_t        = T::Scalar;
	constexpr auto Rows = (T::ColsAtCompileTime > 0 ? T::ColsAtCompileTime - 1 : Eigen::Dynamic);
	constexpr auto Cols = T::RowsAtCompileTime;
	int            n    = X.cols();
	RealMatrix<Real_t, Rows, Cols> E(n - 1, X.rows());
	RealVector<Real_t>             b(n - 1);
	if (n > 1) {
		b = static_cast<Real_t>(0.5) *
		    (X.rightCols(n - 1).colwise().squaredNorm().array() - X.col(0).squaredNorm())
		        .transpose();
		E = (X.rightCols(n - 1).colwise() - X.col(0)).transpose();
	}
	return tuple{E, b};
}

}  // namespace utility

/*
CONSTRAINED MINIBALL ALGORITHM
Returns the sphere of minimum radius that bounds all points in X,
and whose centre lies in a given affine subspace Ax = b.

TEMPLATE PARAMETERS:
-   S (SolutionPrecision): output scalar precision (EXACT or DOUBLE).
-   C (ComputationPrecision): internal arithmetic mode.
      * ComputationPrecision::EXACT (default): runs CGAL::Mpzf + CGAL exact QP.
      * ComputationPrecision::DOUBLE_WITH_FALLBACK (requires S == SolutionPrecision::DOUBLE):
        runs iterative Welzl in IEEE-754 double using row-equilibrated Eigen JacobiSVD with
        deterministic vertex ordering (guaranteeing identical outputs across repeated calls
        and threads). If any numerical certificate fails (ill-conditioning, rank ambiguity,
        inconsistent residual, near-boundary Welzl test, cycling, or post-solve enclosure),
        automatically falls back to exact CGAL::Mpzf + CGAL QP on the original inputs.

INPUTS:
-   d is the dimension of the ambient space.
-   X is a (d x n) matrix whose columns are points in R^d.
-   A is an (m x d) matrix with m <= d.
-   b is a vector in R^m such that Ax = b defines an affine subspace of R^d.
    X, A, and b must have the same scalar type (double or CGAL::Mpzf).
-   used_exact_fallback (optional): if non-null, set to true when DOUBLE_WITH_FALLBACK
    triggered exact fallback, and false otherwise.
-   converter (optional): reusable thread-local TypeConverter<SolutionExactType, double>
    avoiding repeated GMP mpq_t allocation when exact fallback converts its result to double.

RETURNS:
std::tuple with the following elements (in order):
-   the centre of the sphere of minimum radius bounding every point in X.
-   the squared radius of the bounding sphere.
-   a boolean flag that is true if the solution is known to be correct.
*/
template <
	SolutionPrecision    S,
	ComputationPrecision C = ComputationPrecision::EXACT,
	detail::MatrixExpr   X_t,
	detail::MatrixExpr   A_t,
	detail::VectorExpr   b_t>
	requires(S == SolutionPrecision::DOUBLE || C == ComputationPrecision::EXACT) &&
	        std::same_as<typename X_t::Scalar, typename A_t::Scalar> &&
	        std::same_as<typename A_t::Scalar, typename b_t::Scalar> &&
	        detail::CanMultiply<A_t, X_t> && detail::CanMultiply<A_t, b_t>
auto constrained_miniball(
	const X_t&                                         points,
	const A_t&                                         A,
	const b_t&                                         b,
	bool*                                              used_exact_fallback = nullptr,
	utility::TypeConverter<SolutionExactType, double>* converter           = nullptr
) -> std::
	tuple<detail::RealVector<SolutionType<S>, X_t::RowsAtCompileTime>, SolutionType<S>, bool> {
	using detail::ConstrainedMiniballSolver;
	using detail::Index;
	using detail::MatrixXd;
	using detail::Mpzf;
	using detail::VectorXd;
	using std::tuple;
	using std::vector;
	using utility::TypeConverter;

	using Real_t = X_t::Scalar;
	assert(A.rows() == b.rows() && "A.rows() != b.rows()");
	assert(A.cols() == points.rows() && "A.cols() != X.rows()");

	if (used_exact_fallback != nullptr) {
		*used_exact_fallback = false;
	}

	vector<Index> X_idx(static_cast<size_t>(points.cols()));
	std::ranges::iota(X_idx, Index{0});

	if constexpr (C == ComputationPrecision::DOUBLE_WITH_FALLBACK) {
		// Convert input expressions to double only if they are not already double.
		auto to_double_matrix = [](const auto& expr) -> MatrixXd {
			if constexpr (std::same_as<Real_t, double>) {
				return expr.eval();
			} else {
				return expr.unaryExpr([](const Real_t& val) -> double {
					return TypeConverter<Real_t, double>{}(val);
				});
			}
		};
		auto to_double_vector = [](const auto& expr) -> VectorXd {
			if constexpr (std::same_as<Real_t, double>) {
				return expr.eval();
			} else {
				return expr.unaryExpr([](const Real_t& val) -> double {
					return TypeConverter<Real_t, double>{}(val);
				});
			}
		};

		// Deterministic index ordering ensures bitwise-identical results across single-threaded
		// and multi-threaded callers in double precision.
		ConstrainedMiniballSolver<double> double_solver(
			to_double_matrix(points),
			to_double_matrix(A),
			to_double_vector(b)
		);
		auto [centre_d, sq_radius_d, ok] = double_solver.solve_iterative(X_idx);
		if (ok) {
			return tuple{
				detail::RealVector<double, X_t::RowsAtCompileTime>(std::move(centre_d)),
				sq_radius_d,
				true
			};
		}

		// At least one numerical certificate failed; fall back to exact arithmetic on the
		// original inputs and convert the exact result to double.
		// Resize X_idx back to points.cols() because early abort leaves popped indices in i_vec.
		if (used_exact_fallback != nullptr) {
			*used_exact_fallback = true;
		}
		X_idx.resize(static_cast<size_t>(points.cols()));
		std::ranges::iota(X_idx, Index{0});
	}

	// Exact solver path (either requested via ComputationPrecision::EXACT or triggered by
	// fallback).
	std::shuffle(X_idx.begin(), X_idx.end(), std::random_device());
	ConstrainedMiniballSolver<Mpzf> exact_solver(
		points.template cast<Mpzf>(),
		A.template cast<Mpzf>(),
		b.template cast<Mpzf>()
	);
	if constexpr (S == SolutionPrecision::EXACT) {
		return exact_solver.solve_iterative(X_idx);
	} else {
		auto convert_solution = [&](TypeConverter<SolutionExactType, double>& to_double)
			-> tuple<detail::RealVector<double, X_t::RowsAtCompileTime>, double, bool> {
			auto [centre, sqRadius, success] = exact_solver.solve_iterative(X_idx);
			detail::RealVector<double, X_t::RowsAtCompileTime> centre_d(points.rows());
			for (Index i = 0; i < points.rows(); ++i) {
				centre_d[i] = to_double(centre(i));
			}
			const double sqRadius_d = to_double(sqRadius);
			return tuple{std::move(centre_d), sqRadius_d, success};
		};
		if (converter != nullptr) {
			return convert_solution(*converter);
		}
		TypeConverter<SolutionExactType, double> local_converter;
		return convert_solution(local_converter);
	}
}

/* MINIBALL ALGORITHM
Returns the sphere of minimum radius that bounds all points in X.

TEMPLATE PARAMETERS:
-   S (SolutionPrecision): output scalar precision (EXACT or DOUBLE).
-   C (ComputationPrecision): internal arithmetic mode (EXACT or DOUBLE_WITH_FALLBACK).
    See constrained_miniball for determinism and exact-fallback guarantees.

INPUTS:
-   d is the dimension of the ambient space.
-   X is a (d x n) matrix whose columns are points in R^d.
-   used_exact_fallback (optional): see constrained_miniball.
-   converter (optional): see constrained_miniball.

RETURNS:
std::tuple with the following elements (in order):
-   the centre of the sphere of minimum radius bounding every point in X.
-   the squared radius of the bounding sphere.
-   a boolean flag that is true if the solution is known to be correct.
*/
template <
	SolutionPrecision    S,
	ComputationPrecision C = ComputationPrecision::EXACT,
	detail::MatrixExpr   X_t>
	requires(S == SolutionPrecision::DOUBLE || C == ComputationPrecision::EXACT)
auto miniball(
	const X_t&                                         X,
	bool*                                              used_exact_fallback = nullptr,
	utility::TypeConverter<SolutionExactType, double>* converter           = nullptr
) -> std::tuple<detail::RealVector<SolutionType<S>>, SolutionType<S>, bool> {
	using detail::Matrix;
	using detail::Vector;
	using Real_t = X_t::Scalar;
	using Mat    = Matrix<Real_t, 0, X_t::RowsAtCompileTime>;
	using Vec    = Vector<Real_t, X_t::RowsAtCompileTime>;
	return constrained_miniball<S, C>(X, Mat(0, X.rows()), Vec(0), used_exact_fallback, converter);
}

}  // namespace cmb

#endif  // CMB_HPP
