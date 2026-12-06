from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fdtdx.core.physics.modes import (
    ModeTupleType,
    compute_mode,
    compute_mode_polarization_fraction,
    compute_mode_symmetry_reduced,
    sort_modes,
    tidy3d_mode_computation_wrapper,
)


class TestComputeModePolarizationFraction:
    """Test the compute_mode_polarization_fraction function."""

    def test_te_polarization(self):
        """Test TE polarization fraction calculation."""
        # Create a mode with stronger E1 component (TE-like)
        mode = ModeTupleType(
            neff=1.5,
            Ex=np.array([[2.0, 2.0], [2.0, 2.0]]),  # E1 component (axis 0)
            Ey=np.array([[1.0, 1.0], [1.0, 1.0]]),  # E2 component (axis 1)
            Ez=np.array([[0.0, 0.0], [0.0, 0.0]]),
            Hx=np.array([[0.0, 0.0], [0.0, 0.0]]),
            Hy=np.array([[0.0, 0.0], [0.0, 0.0]]),
            Hz=np.array([[0.0, 0.0], [0.0, 0.0]]),
        )

        fraction = compute_mode_polarization_fraction(mode, (0, 1), "te")

        # Expected: |E1|^2 / (|E1|^2 + |E2|^2) = 16 / (16 + 4) = 0.8
        expected = 16.0 / (16.0 + 4.0)
        assert fraction == pytest.approx(expected)

    def test_tm_polarization(self):
        """Test TM polarization fraction calculation."""
        # Create a mode with stronger E2 component (TM-like)
        mode = ModeTupleType(
            neff=1.5,
            Ex=np.array([[1.0, 1.0], [1.0, 1.0]]),  # E1 component (axis 0)
            Ey=np.array([[3.0, 3.0], [3.0, 3.0]]),  # E2 component (axis 1)
            Ez=np.array([[0.0, 0.0], [0.0, 0.0]]),
            Hx=np.array([[0.0, 0.0], [0.0, 0.0]]),
            Hy=np.array([[0.0, 0.0], [0.0, 0.0]]),
            Hz=np.array([[0.0, 0.0], [0.0, 0.0]]),
        )

        fraction = compute_mode_polarization_fraction(mode, (0, 1), "tm")

        # Expected: |E2|^2 / (|E1|^2 + |E2|^2) = 36 / (4 + 36) = 0.9
        expected = 36.0 / (4.0 + 36.0)
        assert fraction == pytest.approx(expected)

    def test_invalid_pol_raises_error(self):
        """Test that invalid polarization raises ValueError."""
        mode = ModeTupleType(
            neff=1.5,
            Ex=np.array([[1.0]]),
            Ey=np.array([[1.0]]),
            Ez=np.array([[0.0]]),
            Hx=np.array([[0.0]]),
            Hy=np.array([[0.0]]),
            Hz=np.array([[0.0]]),
        )

        with pytest.raises(ValueError, match="pol must be 'te' or 'tm'"):
            compute_mode_polarization_fraction(mode, (0, 1), "invalid_pol")


class TestSortModes:
    """Test the sort_modes function."""

    def create_test_modes(self):
        """Helper function to create test modes."""
        mode1 = ModeTupleType(
            neff=2.0 + 0.1j,
            Ex=np.ones((2, 2)),
            Ey=np.ones((2, 2)) * 0.1,
            Ez=np.zeros((2, 2)),
            Hx=np.zeros((2, 2)),
            Hy=np.zeros((2, 2)),
            Hz=np.zeros((2, 2)),
        )
        mode2 = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((2, 2)) * 0.1,
            Ey=np.ones((2, 2)),
            Ez=np.zeros((2, 2)),
            Hx=np.zeros((2, 2)),
            Hy=np.zeros((2, 2)),
            Hz=np.zeros((2, 2)),
        )
        mode3 = ModeTupleType(
            neff=3.0 + 0.1j,
            Ex=np.ones((2, 2)) * 0.6,
            Ey=np.ones((2, 2)) * 0.4,
            Ez=np.zeros((2, 2)),
            Hx=np.zeros((2, 2)),
            Hy=np.zeros((2, 2)),
            Hz=np.zeros((2, 2)),
        )
        return [mode1, mode2, mode3]

    def test_sort_no_filter(self):
        """Test sorting without polarization filter."""
        modes = self.create_test_modes()
        sorted_modes = sort_modes(modes, None, (0, 1))

        # Should be sorted by descending real part of neff
        expected_order = [3.0, 2.0, 1.5]
        actual_order = [float(np.real(m.neff)) for m in sorted_modes]
        assert actual_order == expected_order

    def test_sort_te_filter(self):
        """Test sorting with TE polarization filter."""
        modes = self.create_test_modes()
        sorted_modes = sort_modes(modes, "te", (0, 1))

        # mode1 has strong Ex (TE-like), mode2 has weak Ex, mode3 is mixed but Ex > Ey
        # TE modes should come first, sorted by neff
        assert sorted_modes[0].neff == 3.0 + 0.1j  # Highest neff TE-like
        assert sorted_modes[1].neff == 2.0 + 0.1j  # TE-like
        assert sorted_modes[2].neff == 1.5 + 0.1j  # TM-like

    def test_sort_tm_filter(self):
        """Test sorting with TM polarization filter."""
        modes = self.create_test_modes()
        sorted_modes = sort_modes(modes, "tm", (0, 1))

        # mode2 has strong Ey (TM-like), should come first among TM modes
        assert sorted_modes[0].neff == 1.5 + 0.1j  # Most TM-like
        # The other modes should follow


class TestComputeMode:
    """Test the compute_mode function."""

    def test_only_bend_radius_raises(self):
        """Setting bend_radius without bend_axis raises ValueError."""
        inv_permittivities = jnp.ones((1, 5, 6, 1))
        with pytest.raises(ValueError, match="both be set or both be None"):
            compute_mode(2e14, inv_permittivities, 1.0, 1e-8, "+", bend_radius=5e-6)

    def test_only_bend_axis_raises(self):
        """Setting bend_axis without bend_radius raises ValueError."""
        inv_permittivities = jnp.ones((1, 5, 6, 1))
        with pytest.raises(ValueError, match="both be set or both be None"):
            compute_mode(2e14, inv_permittivities, 1.0, 1e-8, "+", bend_axis=1)

    def test_invalid_permittivities_shape(self):
        """Test that invalid permittivities shape raises exception."""
        frequency = 2e14
        # 3D array but not squeezable to 2D
        inv_permittivities = jnp.ones((3, 2, 2, 2))
        inv_permeabilities = 1.0
        resolution = 1e-8

        with pytest.raises(Exception, match="Invalid shape of inv_permittivities"):
            compute_mode(frequency, inv_permittivities, inv_permeabilities, resolution, "+")

    def test_invalid_permeabilities_shape(self):
        """Test that invalid permeabilities shape raises exception."""
        frequency = 2e14
        inv_permittivities = jnp.ones((3, 1, 5, 5))
        # Invalid: 4D array with no singleton spatial dim
        inv_permeabilities = jnp.ones((3, 2, 2, 2))
        resolution = 1e-8

        with pytest.raises(Exception, match="Invalid shape of inv_permeabilities"):
            compute_mode(frequency, inv_permittivities, inv_permeabilities, resolution, "+")

    def test_invalid_transverse_coords_shape(self):
        """Transverse coordinate arrays must match the mode cross-section shape."""
        inv_permittivities = jnp.ones((1, 2, 2, 1))

        with pytest.raises(ValueError, match="length 3"):
            compute_mode(
                frequency=2e14,
                inv_permittivities=inv_permittivities,
                inv_permeabilities=1.0,
                resolution=1e-8,
                direction="+",
                transverse_coords=[np.asarray([0.0, 1.0]), np.asarray([0.0, 1.0, 2.0])],
            )

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_transverse_coords_passed_to_tidy3d_and_normalization(self, mock_normalize, mock_tidy3d_wrapper):
        """Non-uniform transverse coordinates are passed through and used for normalization weights."""
        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((3, 3), dtype=np.complex64),
            Ey=np.ones((3, 3), dtype=np.complex64),
            Ez=np.ones((3, 3), dtype=np.complex64),
            Hx=np.ones((3, 3), dtype=np.complex64),
            Hy=np.ones((3, 3), dtype=np.complex64),
            Hz=np.ones((3, 3), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 3, 3, 1), dtype=jnp.complex64),
            jnp.ones((3, 3, 3, 1), dtype=jnp.complex64),
        )

        compute_mode(
            frequency=2e14,
            inv_permittivities=jnp.ones((1, 3, 3, 1)),
            inv_permeabilities=1.0,
            resolution=1e-8,
            direction="+",
            transverse_coords=[np.asarray([0.0, 1e-6, 3e-6, 4e-6]), np.asarray([0.0, 2e-6, 5e-6, 6e-6])],
        )

        wrapper_kwargs = mock_tidy3d_wrapper.call_args.kwargs
        assert np.allclose(wrapper_kwargs["coords"][0], [0.0, 1.0, 3.0, 4.0])
        assert np.allclose(wrapper_kwargs["coords"][1], [0.0, 2.0, 5.0, 6.0])

        normalize_kwargs = mock_normalize.call_args.kwargs
        assert normalize_kwargs["axis"] == 2

        expected_area = jnp.asarray(
            [
                [[2e-12], [3e-12], [1e-12]],
                [[4e-12], [6e-12], [2e-12]],
                [[2e-12], [3e-12], [1e-12]],
            ],
            dtype=jnp.float32,
        )
        assert jnp.allclose(normalize_kwargs["area_weights"], expected_area)

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_transverse_coords_passed_to_tidy3d_and_normalization_2d(self, mock_normalize, mock_tidy3d_wrapper):
        """Non-uniform transverse coordinates are passed through and used for normalization weights."""

        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((5,), dtype=np.complex64),
            Ey=np.ones((5,), dtype=np.complex64),
            Ez=np.ones((5,), dtype=np.complex64),
            Hx=np.ones((5,), dtype=np.complex64),
            Hy=np.ones((5,), dtype=np.complex64),
            Hz=np.ones((5,), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 2, 5, 1), dtype=jnp.complex64),
            jnp.ones((3, 2, 5, 1), dtype=jnp.complex64),
        )

        compute_mode(
            frequency=2e14,
            inv_permittivities=jnp.ones((1, 2, 5, 1)),
            inv_permeabilities=1.0,
            resolution=1e-8,
            direction="+",
            transverse_coords=[
                np.asarray([0.0, 1e-6, 2e-6]),  # Uniform spacing of 1um
                np.asarray([0.0, 2e-6, 5e-6, 6e-6, 8e-6, 9e-6]),  # Non-uniform spacing
            ],
        )

        wrapper_kwargs = mock_tidy3d_wrapper.call_args.kwargs

        # since mode_2d triggers, the mode solver will called for the 1d mode
        assert np.allclose(wrapper_kwargs["coords"][0], [0.0, 1.0])
        assert np.allclose(wrapper_kwargs["coords"][1], [0.0, 2.0, 5.0, 6.0, 8.0, 9.0])

        normalize_kwargs = mock_normalize.call_args.kwargs
        assert normalize_kwargs["axis"] == 2

        expected_area = jnp.asarray(
            [
                [[2e-12], [3e-12], [1e-12], [2e-12], [1e-12]],
                [[2e-12], [3e-12], [1e-12], [2e-12], [1e-12]],
            ],
            dtype=jnp.float32,
        )

        assert jnp.allclose(normalize_kwargs["area_weights"], expected_area)


class TestAnisotropicModeComputation:
    """Test anisotropic material handling in compute_mode."""

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_anisotropic_permittivity_rotation_propagation_axis_0(self, mock_normalize, mock_tidy3d_wrapper):
        """Test that anisotropic permittivity is rotated correctly for propagation along axis 0.

        When propagation is along x (axis 0), tidy3d (x,y,z) maps to physical (y,z,x).
        So physical permittivity (eps_x, eps_y, eps_z) should become tidy3d (eps_y, eps_z, eps_x).
        """
        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((5, 6), dtype=np.complex64),
            Ey=np.ones((5, 6), dtype=np.complex64),
            Ez=np.ones((5, 6), dtype=np.complex64),
            Hx=np.ones((5, 6), dtype=np.complex64),
            Hy=np.ones((5, 6), dtype=np.complex64),
            Hz=np.ones((5, 6), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
        )

        # Anisotropic permittivity with distinct values: eps_x=2, eps_y=3, eps_z=4
        # Shape: (3, 1, 5, 6) - propagation along axis 0
        inv_permittivities = jnp.zeros((3, 1, 5, 6))
        inv_permittivities = inv_permittivities.at[0].set(1 / 2.0)  # eps_x = 2
        inv_permittivities = inv_permittivities.at[1].set(1 / 3.0)  # eps_y = 3
        inv_permittivities = inv_permittivities.at[2].set(1 / 4.0)  # eps_z = 4

        compute_mode(
            frequency=2e14,
            inv_permittivities=inv_permittivities,
            inv_permeabilities=1.0,
            resolution=1e-8,
            direction="+",
        )

        # Check what was passed to tidy3d_wrapper
        call_args = mock_tidy3d_wrapper.call_args
        perm_passed = call_args.kwargs["permittivity_cross_section"]

        # For propagation along axis 0: perm_idx = [1, 2, 0]
        # So tidy3d should receive (eps_y, eps_z, eps_x) = (3, 4, 2)
        assert perm_passed.shape[0] == 3
        assert np.allclose(perm_passed[0], 3.0)  # tidy3d x component = physical y
        assert np.allclose(perm_passed[1], 4.0)  # tidy3d y component = physical z
        assert np.allclose(perm_passed[2], 2.0)  # tidy3d z component = physical x

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_anisotropic_permittivity_rotation_propagation_axis_1(self, mock_normalize, mock_tidy3d_wrapper):
        """Test that anisotropic permittivity is rotated correctly for propagation along axis 1.

        When propagation is along y (axis 1), tidy3d (x,y,z) maps to physical (x,z,y).
        So physical permittivity (eps_x, eps_y, eps_z) should become tidy3d (eps_x, eps_z, eps_y).
        """
        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((5, 6), dtype=np.complex64),
            Ey=np.ones((5, 6), dtype=np.complex64),
            Ez=np.ones((5, 6), dtype=np.complex64),
            Hx=np.ones((5, 6), dtype=np.complex64),
            Hy=np.ones((5, 6), dtype=np.complex64),
            Hz=np.ones((5, 6), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 5, 1, 6), dtype=jnp.complex64),
            jnp.ones((3, 5, 1, 6), dtype=jnp.complex64),
        )

        # Anisotropic permittivity with distinct values: eps_x=2, eps_y=3, eps_z=4
        # Shape: (3, 5, 1, 6) - propagation along axis 1
        inv_permittivities = jnp.zeros((3, 5, 1, 6))
        inv_permittivities = inv_permittivities.at[0].set(1 / 2.0)  # eps_x = 2
        inv_permittivities = inv_permittivities.at[1].set(1 / 3.0)  # eps_y = 3
        inv_permittivities = inv_permittivities.at[2].set(1 / 4.0)  # eps_z = 4

        compute_mode(
            frequency=2e14,
            inv_permittivities=inv_permittivities,
            inv_permeabilities=1.0,
            resolution=1e-8,
            direction="+",
        )

        # Check what was passed to tidy3d_wrapper
        call_args = mock_tidy3d_wrapper.call_args
        perm_passed = call_args.kwargs["permittivity_cross_section"]

        # For propagation along axis 1: perm_idx = [0, 2, 1]
        # So tidy3d should receive (eps_x, eps_z, eps_y) = (2, 4, 3)
        assert perm_passed.shape[0] == 3
        assert np.allclose(perm_passed[0], 2.0)  # tidy3d x component = physical x
        assert np.allclose(perm_passed[1], 4.0)  # tidy3d y component = physical z
        assert np.allclose(perm_passed[2], 3.0)  # tidy3d z component = physical y

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_anisotropic_permittivity_rotation_propagation_axis_2(self, mock_normalize, mock_tidy3d_wrapper):
        """Test that anisotropic permittivity is unchanged for propagation along axis 2.

        When propagation is along z (axis 2), tidy3d (x,y,z) maps directly to physical (x,y,z).
        So physical permittivity (eps_x, eps_y, eps_z) stays as (eps_x, eps_y, eps_z).
        """
        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((5, 6), dtype=np.complex64),
            Ey=np.ones((5, 6), dtype=np.complex64),
            Ez=np.ones((5, 6), dtype=np.complex64),
            Hx=np.ones((5, 6), dtype=np.complex64),
            Hy=np.ones((5, 6), dtype=np.complex64),
            Hz=np.ones((5, 6), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
        )

        # Anisotropic permittivity with distinct values: eps_x=2, eps_y=3, eps_z=4
        # Shape: (3, 5, 6, 1) - propagation along axis 2
        inv_permittivities = jnp.zeros((3, 5, 6, 1))
        inv_permittivities = inv_permittivities.at[0].set(1 / 2.0)  # eps_x = 2
        inv_permittivities = inv_permittivities.at[1].set(1 / 3.0)  # eps_y = 3
        inv_permittivities = inv_permittivities.at[2].set(1 / 4.0)  # eps_z = 4

        compute_mode(
            frequency=2e14,
            inv_permittivities=inv_permittivities,
            inv_permeabilities=1.0,
            resolution=1e-8,
            direction="+",
        )

        # Check what was passed to tidy3d_wrapper
        call_args = mock_tidy3d_wrapper.call_args
        perm_passed = call_args.kwargs["permittivity_cross_section"]

        # For propagation along axis 2: perm_idx = [0, 1, 2]
        # So tidy3d should receive (eps_x, eps_y, eps_z) = (2, 3, 4) - unchanged
        assert perm_passed.shape[0] == 3
        assert np.allclose(perm_passed[0], 2.0)  # tidy3d x component = physical x
        assert np.allclose(perm_passed[1], 3.0)  # tidy3d y component = physical y
        assert np.allclose(perm_passed[2], 4.0)  # tidy3d z component = physical z

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_anisotropic_permeability_rotation(self, mock_normalize, mock_tidy3d_wrapper):
        """Test that anisotropic permeability is rotated correctly."""
        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((5, 6), dtype=np.complex64),
            Ey=np.ones((5, 6), dtype=np.complex64),
            Ez=np.ones((5, 6), dtype=np.complex64),
            Hx=np.ones((5, 6), dtype=np.complex64),
            Hy=np.ones((5, 6), dtype=np.complex64),
            Hz=np.ones((5, 6), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
        )

        # Anisotropic permittivity and permeability
        # Shape: (3, 1, 5, 6) - propagation along axis 0
        inv_permittivities = jnp.zeros((3, 1, 5, 6))
        inv_permittivities = inv_permittivities.at[0].set(1 / 2.0)  # eps_x = 2
        inv_permittivities = inv_permittivities.at[1].set(1 / 3.0)  # eps_y = 3
        inv_permittivities = inv_permittivities.at[2].set(1 / 4.0)  # eps_z = 4
        # Anisotropic permeability: mu_x=1.1, mu_y=1.2, mu_z=1.3
        inv_permeabilities = jnp.zeros((3, 1, 5, 6))
        inv_permeabilities = inv_permeabilities.at[0].set(1 / 1.1)  # mu_x = 1.1
        inv_permeabilities = inv_permeabilities.at[1].set(1 / 1.2)  # mu_y = 1.2
        inv_permeabilities = inv_permeabilities.at[2].set(1 / 1.3)  # mu_z = 1.3

        compute_mode(
            frequency=2e14,
            inv_permittivities=inv_permittivities,
            inv_permeabilities=inv_permeabilities,
            resolution=1e-8,
            direction="+",
        )

        # Check what was passed to tidy3d_wrapper
        call_args = mock_tidy3d_wrapper.call_args
        perm_passed = call_args.kwargs["permeability_cross_section"]

        # For propagation along axis 0: perm_idx = [1, 2, 0]
        # So tidy3d should receive (mu_y, mu_z, mu_x) = (1.2, 1.3, 1.1)
        assert perm_passed.shape[0] == 3
        assert np.allclose(perm_passed[0], 1.2, rtol=1e-5)  # tidy3d x = physical y
        assert np.allclose(perm_passed[1], 1.3, rtol=1e-5)  # tidy3d y = physical z
        assert np.allclose(perm_passed[2], 1.1, rtol=1e-5)  # tidy3d z = physical x

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_isotropic_permittivity_no_rotation_needed(self, mock_normalize, mock_tidy3d_wrapper):
        """Test that isotropic permittivity (1 component) is not affected by rotation logic."""
        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((5, 6), dtype=np.complex64),
            Ey=np.ones((5, 6), dtype=np.complex64),
            Ez=np.ones((5, 6), dtype=np.complex64),
            Hx=np.ones((5, 6), dtype=np.complex64),
            Hy=np.ones((5, 6), dtype=np.complex64),
            Hz=np.ones((5, 6), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
        )

        # Isotropic permittivity (1 component): eps=4.0
        # Shape: (1, 1, 5, 6) - propagation along axis 0
        inv_permittivities = jnp.ones((1, 1, 5, 6)) * 0.25  # eps = 4.0

        compute_mode(
            frequency=2e14,
            inv_permittivities=inv_permittivities,
            inv_permeabilities=1.0,
            resolution=1e-8,
            direction="+",
        )

        # Check what was passed to tidy3d_wrapper
        call_args = mock_tidy3d_wrapper.call_args
        perm_passed = call_args.kwargs["permittivity_cross_section"]

        # Isotropic case: should have 1 component and value should be preserved
        assert perm_passed.shape[0] == 1
        assert np.allclose(perm_passed[0], 4.0)

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_full_anisotropy_permittivity_9_components(self, mock_normalize, mock_tidy3d_wrapper):
        """Test 9-component full anisotropy permittivity (matrix inversion + rotation)."""
        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((5, 6), dtype=np.complex64),
            Ey=np.ones((5, 6), dtype=np.complex64),
            Ez=np.ones((5, 6), dtype=np.complex64),
            Hx=np.ones((5, 6), dtype=np.complex64),
            Hy=np.ones((5, 6), dtype=np.complex64),
            Hz=np.ones((5, 6), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
        )

        # Full 9-component anisotropy: diagonal inv_permittivity matrix
        # inv_eps = diag(1/2, 1/3, 1/4) => eps = diag(2, 3, 4)
        # Shape: (9, 1, 5, 6) - propagation along axis 0
        inv_permittivities = jnp.zeros((9, 1, 5, 6))
        inv_permittivities = inv_permittivities.at[0].set(1 / 2.0)  # inv_eps_xx
        inv_permittivities = inv_permittivities.at[4].set(1 / 3.0)  # inv_eps_yy
        inv_permittivities = inv_permittivities.at[8].set(1 / 4.0)  # inv_eps_zz

        compute_mode(
            frequency=2e14,
            inv_permittivities=inv_permittivities,
            inv_permeabilities=1.0,
            resolution=1e-8,
            direction="+",
        )

        # Verify the wrapper was called with 9-component permittivity
        call_args = mock_tidy3d_wrapper.call_args
        perm_passed = call_args.kwargs["permittivity_cross_section"]
        assert perm_passed.shape[0] == 9
        # Verify that the matrix inversion and axis rotation were applied correctly.
        # Input inv_permittivities diagonal: [0]=1/2 (xx), [4]=1/3 (yy), [8]=1/4 (zz).
        # After inversion: eps_xx=2, eps_yy=3, eps_zz=4.
        # After axis rotation for propagation_axis=0 (perm_idx_full_anisotropy=[4,5,3,7,8,6,1,2,0]):
        #   perm_passed[0] = eps_yy = 3.0
        #   perm_passed[4] = eps_zz = 4.0
        # perm_passed has shape (9, Ny, Nz) = (9, 5, 6)
        perm_yy_after_rotation = float(np.mean(np.array(perm_passed[0])))
        perm_zz_after_rotation = float(np.mean(np.array(perm_passed[4])))
        assert abs(perm_yy_after_rotation - 3.0) < 0.1, (
            f"Expected eps_yy≈3.0 after inversion+rotation, got {perm_yy_after_rotation:.3f}"
        )
        assert abs(perm_zz_after_rotation - 4.0) < 0.1, (
            f"Expected eps_zz≈4.0 after inversion+rotation, got {perm_zz_after_rotation:.3f}"
        )

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_full_anisotropy_permeability_9_components(self, mock_normalize, mock_tidy3d_wrapper):
        """Test 9-component full anisotropy permeability (matrix inversion + rotation)."""
        mock_mode = ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones((5, 6), dtype=np.complex64),
            Ey=np.ones((5, 6), dtype=np.complex64),
            Ez=np.ones((5, 6), dtype=np.complex64),
            Hx=np.ones((5, 6), dtype=np.complex64),
            Hy=np.ones((5, 6), dtype=np.complex64),
            Hz=np.ones((5, 6), dtype=np.complex64),
        )
        mock_tidy3d_wrapper.return_value = [mock_mode]
        mock_normalize.return_value = (
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
        )

        # 3-component permittivity
        inv_permittivities = jnp.zeros((3, 1, 5, 6))
        inv_permittivities = inv_permittivities.at[0].set(1 / 2.0)
        inv_permittivities = inv_permittivities.at[1].set(1 / 3.0)
        inv_permittivities = inv_permittivities.at[2].set(1 / 4.0)

        # Full 9-component anisotropic permeability: diagonal
        # Shape: (9, 1, 5, 6) - propagation along axis 0
        inv_permeabilities = jnp.zeros((9, 1, 5, 6))
        inv_permeabilities = inv_permeabilities.at[0].set(1 / 1.1)  # inv_mu_xx
        inv_permeabilities = inv_permeabilities.at[4].set(1 / 1.2)  # inv_mu_yy
        inv_permeabilities = inv_permeabilities.at[8].set(1 / 1.3)  # inv_mu_zz

        compute_mode(
            frequency=2e14,
            inv_permittivities=inv_permittivities,
            inv_permeabilities=inv_permeabilities,
            resolution=1e-8,
            direction="+",
        )

        # Verify the wrapper was called with 9-component permeability
        call_args = mock_tidy3d_wrapper.call_args
        perm_passed = call_args.kwargs["permeability_cross_section"]
        assert perm_passed.shape[0] == 9


class TestBackwardModePhaseConvention:
    """Regression tests for the spurious global ±i phase on backward ("-") modes (tidy3d >= 2.9).

    "+" and "-" modes must share the same phase convention exactly.
    """

    frequency = 3e8 / 1.55e-6
    resolution = 100e-9

    def _strip_waveguide_inv_eps(self, num_components: int):
        """Strip waveguide cross-section, propagation along x (axis 0)."""
        shape = (num_components, 1, 20, 15)
        eps = np.ones(shape)
        core = (slice(None), slice(None), slice(7, 13), slice(6, 10))
        if num_components == 1:
            eps[core] = 3.48**2
        elif num_components == 3:
            eps[0][core[1:]] = 3.48**2
            eps[1][core[1:]] = 3.40**2
            eps[2][core[1:]] = 3.45**2
        elif num_components == 9:
            # symmetric (reciprocal) tensor with off-diagonal xy coupling;
            # inv_permittivities holds the INVERSE tensor, so build eps first
            eps_full = np.tile(np.eye(3).reshape(9, 1, 1, 1), (1, *shape[1:]))
            eps_mat = np.array(
                [
                    [3.48**2, 0.3, 0.0],
                    [0.3, 3.40**2, 0.0],
                    [0.0, 0.0, 3.45**2],
                ]
            )
            inv_mat = np.linalg.inv(eps_mat)
            for i in range(9):
                eps_full[i][core[1:]] = inv_mat.reshape(9)[i]
            return jnp.asarray(eps_full)
        return jnp.asarray(1.0 / eps)

    def _compute_both_directions(self, inv_eps):
        results = {}
        for direction in ["+", "-"]:
            E, H, neff = compute_mode(
                frequency=self.frequency,
                inv_permittivities=inv_eps,
                inv_permeabilities=1.0,
                resolution=self.resolution,
                direction=direction,
                mode_index=0,
            )
            results[direction] = (np.asarray(E), np.asarray(H), complex(neff))
        return results

    def _assert_backward_is_reciprocity_transform(self, results, propagation_axis=0):
        Ep, Hp, neff_p = results["+"]
        Em, Hm, neff_m = results["-"]

        assert neff_m == pytest.approx(neff_p, rel=1e-6)

        # reciprocity transform in the physical frame: longitudinal E and
        # transverse H flip sign, transverse E and longitudinal H are unchanged
        expected_E = Ep.copy()
        expected_E[propagation_axis] *= -1
        expected_H = -Hp.copy()
        expected_H[propagation_axis] *= -1

        scale = np.abs(Ep).max()
        np.testing.assert_allclose(Em, expected_E, atol=1e-5 * scale)
        np.testing.assert_allclose(Hm, expected_H, atol=1e-5 * np.abs(Hp).max())

        # real Poynting flux must be -1 (normalized) along the propagation axis
        S = np.cross(np.conj(Em), Hm, axisa=0, axisb=0, axisc=0)
        flux = 0.5 * np.real(S[propagation_axis]).sum()
        assert flux == pytest.approx(-1.0, abs=1e-3)

        # lossless mode: transverse E of the backward mode must be purely real
        # (the ±i bug made it purely imaginary)
        transverse = [ax for ax in range(3) if ax != propagation_axis]
        max_trans = max(np.abs(Em[ax]).max() for ax in transverse)
        for ax in transverse:
            assert np.abs(Em[ax].imag).max() <= 1e-5 * max_trans

    def test_backward_mode_isotropic(self):
        """Isotropic (diagonal solver path): '-' equals reciprocity transform of '+'."""
        results = self._compute_both_directions(self._strip_waveguide_inv_eps(1))
        self._assert_backward_is_reciprocity_transform(results)

    def test_backward_mode_diagonal_anisotropic(self):
        """Diagonal anisotropic (3 components): '-' equals reciprocity transform of '+'."""
        results = self._compute_both_directions(self._strip_waveguide_inv_eps(3))
        self._assert_backward_is_reciprocity_transform(results)

    def test_backward_mode_symmetric_tensorial(self):
        """Symmetric tensorial eps (9 components, reciprocal): tensorial solver path."""
        try:
            results = self._compute_both_directions(self._strip_waveguide_inv_eps(9))
        except Exception as e:  # tidy3d raises inside a jax.pure_callback (JaxRuntimeError)
            if "tensorial mode solver" in str(e):
                pytest.skip("tensorial mode solver requires tidy3d-extras")
            raise
        self._assert_backward_is_reciprocity_transform(results)

    def test_backward_mode_non_reciprocal_raises(self):
        """Asymmetric (non-reciprocal) eps tensor: '-' is not supported and must raise."""
        eps = np.tile(np.eye(3).reshape(9, 1, 1), (1, 20, 15))
        eps[1] = 0.3  # eps_xy != eps_yx
        with pytest.raises(NotImplementedError, match="reciprocity"):
            tidy3d_mode_computation_wrapper(
                frequency=self.frequency,
                permittivity_cross_section=eps,
                coords=[np.arange(21) * 0.1, np.arange(16) * 0.1],
                direction="-",
            )


class TestTidy3DModeComputationWrapper:
    """Test the tidy3d_mode_computation_wrapper function."""

    def create_mock_eh_data(self, shape, num_modes=1):
        """Helper to create properly structured mock EH data."""
        # Create numpy arrays with proper shape and add squeeze method
        if num_modes == 1:
            # Single mode - 2D arrays
            E_data = (
                np.ones(shape, dtype=np.complex64),
                np.ones(shape, dtype=np.complex64),
                np.ones(shape, dtype=np.complex64),
            )
            H_data = (
                np.ones(shape, dtype=np.complex64),
                np.ones(shape, dtype=np.complex64),
                np.ones(shape, dtype=np.complex64),
            )
        else:
            # Multiple modes - 3D arrays with mode dimension last
            E_data = (
                np.ones((*shape, num_modes), dtype=np.complex64),
                np.ones((*shape, num_modes), dtype=np.complex64),
                np.ones((*shape, num_modes), dtype=np.complex64),
            )
            H_data = (
                np.ones((*shape, num_modes), dtype=np.complex64),
                np.ones((*shape, num_modes), dtype=np.complex64),
                np.ones((*shape, num_modes), dtype=np.complex64),
            )

        # Create a mock object that behaves like the expected EH structure
        class MockEH:
            def __init__(self, E_data, H_data):
                self.E_data = E_data
                self.H_data = H_data

            def squeeze(self):
                # Return a tuple that can be unpacked as ((Ex, Ey, Ez), (Hx, Hy, Hz))
                return (self.E_data, self.H_data)

        return MockEH(E_data, H_data)

    @patch("fdtdx.core.physics.modes._compute_modes")
    def test_single_mode(self, mock_compute_modes):
        """Test single mode computation."""
        # Create properly structured mock data
        mock_EH = self.create_mock_eh_data((5, 5), num_modes=1)
        mock_neffs = 1.5 + 0.1j

        mock_compute_modes.return_value = (mock_EH, mock_neffs, None)

        # Test inputs
        frequency = 2e14
        permittivity = np.ones((3, 5, 5))
        coords = [np.linspace(0, 1, 6), np.linspace(0, 1, 6)]  # x, y coordinates

        modes = tidy3d_mode_computation_wrapper(
            frequency=frequency, permittivity_cross_section=permittivity, coords=coords, direction="+", num_modes=1
        )

        assert len(modes) == 1
        assert modes[0].neff == 1.5 + 0.1j
        assert modes[0].Ex.shape == (5, 5)

    @patch("fdtdx.core.physics.modes._compute_modes")
    def test_multiple_modes(self, mock_compute_modes):
        """Test multiple mode computation."""
        # Create properly structured mock data for multiple modes
        mock_EH = self.create_mock_eh_data((5, 5), num_modes=3)
        mock_neffs = np.array([1.5 + 0.1j, 1.4 + 0.1j, 1.3 + 0.1j])

        mock_compute_modes.return_value = (mock_EH, mock_neffs, None)

        frequency = 2e14
        permittivity = np.ones((3, 5, 5))
        coords = [np.linspace(0, 1, 6), np.linspace(0, 1, 6)]

        modes = tidy3d_mode_computation_wrapper(
            frequency=frequency, permittivity_cross_section=permittivity, coords=coords, direction="+", num_modes=3
        )

        assert len(modes) == 3
        assert modes[0].neff == 1.5 + 0.1j
        assert modes[1].neff == 1.4 + 0.1j
        assert modes[2].neff == 1.3 + 0.1j

    @patch("fdtdx.core.physics.modes._compute_modes")
    def test_with_permeability(self, mock_compute_modes):
        """Test mode computation with permeability cross-section."""
        mock_EH = self.create_mock_eh_data((4, 4), num_modes=1)
        mock_neffs = 1.6 + 0.2j

        mock_compute_modes.return_value = (mock_EH, mock_neffs, None)

        frequency = 2e14
        permittivity = np.ones((3, 4, 4))
        permeability = np.ones((3, 4, 4)) * 2.0  # Non-unity permeability
        coords = [np.linspace(0, 1, 5), np.linspace(0, 1, 5)]

        modes = tidy3d_mode_computation_wrapper(
            frequency=frequency,
            permittivity_cross_section=permittivity,
            coords=coords,
            direction="+",
            permeability_cross_section=permeability,
            num_modes=1,
        )

        assert len(modes) == 1
        assert modes[0].neff == 1.6 + 0.2j

    @patch("fdtdx.core.physics.modes._compute_modes")
    def test_scalar_permeability_is_broadcast_to_cross_section(self, mock_compute_modes):
        """A scalar permeability must reach the solver as nine arrays of the cross-section shape.

        tidy3d >= 2.13 rejects the (9, 1, 1, 1) array that results from expanding a scalar directly.
        """
        mock_compute_modes.return_value = (self.create_mock_eh_data((4, 6), num_modes=1), 1.6, None)

        tidy3d_mode_computation_wrapper(
            frequency=2e14,
            permittivity_cross_section=np.ones((3, 4, 6)),
            coords=[np.linspace(0, 1, 5), np.linspace(0, 1, 7)],
            direction="+",
            permeability_cross_section=2.0,
            num_modes=1,
        )

        mu_cross = np.asarray(mock_compute_modes.call_args.kwargs["mu_cross"])
        assert mu_cross.shape == (9, 4, 6)
        expected_diagonal = np.array([2.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0])
        np.testing.assert_allclose(mu_cross, expected_diagonal[:, None, None] * np.ones((9, 4, 6)))

    def test_scalar_permeability_with_tidy3d_mode_solver(self):
        """The real tidy3d solver gives the same mode for a scalar permeability, an array and none."""
        n1, n2 = 20, 16
        coords = [np.linspace(-1.0, 1.0, n1 + 1), np.linspace(-1.0, 1.0, n2 + 1)]  # micrometers
        eps = np.full((n1, n2), 1.44**2)
        eps[6:14, 5:11] = 3.476**2
        kwargs = dict(
            frequency=299792458 / 1.55e-6,
            permittivity_cross_section=np.stack([eps] * 3),
            coords=coords,
            direction="+",
            num_modes=2,
        )

        reference = tidy3d_mode_computation_wrapper(**kwargs)[0]
        for permeability in (1.0, np.ones((3, n1, n2))):
            mode = tidy3d_mode_computation_wrapper(**kwargs, permeability_cross_section=permeability)[0]
            assert mode.neff == pytest.approx(reference.neff, rel=1e-6)


class TestComputeModeBendPassthrough:
    """Tests that bend args are correctly converted and passed to tidy3d_mode_computation_wrapper."""

    def _make_mock_mode(self, shape=(5, 6)):
        return ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones(shape, dtype=np.complex64),
            Ey=np.ones(shape, dtype=np.complex64),
            Ez=np.ones(shape, dtype=np.complex64),
            Hx=np.ones(shape, dtype=np.complex64),
            Hy=np.ones(shape, dtype=np.complex64),
            Hz=np.ones(shape, dtype=np.complex64),
        )

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_no_bend_passes_none_to_wrapper(self, mock_normalize, mock_wrapper):
        """Without bend args, None is passed for bend_radius, bend_axis, and plane_center."""
        mock_wrapper.return_value = [self._make_mock_mode()]
        mock_normalize.return_value = (
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
        )

        compute_mode(2e14, jnp.ones((1, 5, 6, 1)), 1.0, 1e-8, "+")

        kwargs = mock_wrapper.call_args.kwargs
        assert kwargs["bend_radius"] is None
        assert kwargs["bend_axis"] is None
        assert kwargs["plane_center"] is None

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_bend_radius_converted_meters_to_micrometers(self, mock_normalize, mock_wrapper):
        """bend_radius is divided by 1e-6 before being passed to tidy3d (m → µm)."""
        mock_wrapper.return_value = [self._make_mock_mode()]
        mock_normalize.return_value = (
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
        )

        compute_mode(2e14, jnp.ones((1, 5, 6, 1)), 1.0, 1e-8, "+", bend_radius=5e-6, bend_axis=0)

        kwargs = mock_wrapper.call_args.kwargs
        assert kwargs["bend_radius"] == pytest.approx(5.0)  # 5e-6 m = 5.0 µm

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_bend_axis_remapped_z_propagation(self, mock_normalize, mock_wrapper):
        """For z-propagation, transverse axes are [0,1]: physical bend_axis=1 → tidy3d index 1."""
        mock_wrapper.return_value = [self._make_mock_mode()]
        mock_normalize.return_value = (
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
        )

        # z-propagation: inv_permittivities shape (1, 5, 6, 1), singleton at dim 3
        compute_mode(2e14, jnp.ones((1, 5, 6, 1)), 1.0, 1e-8, "+", bend_radius=10e-6, bend_axis=1)

        kwargs = mock_wrapper.call_args.kwargs
        assert kwargs["bend_axis"] == 1  # transverse_axes=[0,1], index(1)=1

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_bend_axis_remapped_x_propagation(self, mock_normalize, mock_wrapper):
        """For x-propagation, transverse axes are [1,2]: physical bend_axis=2 → tidy3d index 1."""
        mock_wrapper.return_value = [self._make_mock_mode()]
        mock_normalize.return_value = (
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
            jnp.ones((3, 1, 5, 6), dtype=jnp.complex64),
        )

        # x-propagation: inv_permittivities shape (1, 1, 5, 6), singleton at dim 1
        compute_mode(2e14, jnp.ones((1, 1, 5, 6)), 1.0, 1e-8, "+", bend_radius=10e-6, bend_axis=2)

        kwargs = mock_wrapper.call_args.kwargs
        assert kwargs["bend_axis"] == 1  # transverse_axes=[1,2], index(2)=1

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_plane_center_is_midpoint_of_transverse_coords(self, mock_normalize, mock_wrapper):
        """plane_center is computed as the midpoint of each transverse coordinate array."""
        mock_wrapper.return_value = [self._make_mock_mode()]
        mock_normalize.return_value = (
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
            jnp.ones((3, 5, 6, 1), dtype=jnp.complex64),
        )

        resolution = 1e-8
        # z-propagation with transverse dims 5 (x) and 6 (y)
        # coords[0] = np.arange(6) * resolution/1e-6, so last = 5 * resolution/1e-6
        # coords[1] = np.arange(7) * resolution/1e-6, so last = 6 * resolution/1e-6
        compute_mode(2e14, jnp.ones((1, 5, 6, 1)), 1.0, resolution, "+", bend_radius=5e-6, bend_axis=0)

        kwargs = mock_wrapper.call_args.kwargs
        expected = (0.5 * 5 * resolution / 1e-6, 0.5 * 6 * resolution / 1e-6)
        assert kwargs["plane_center"] == pytest.approx(expected)


class TestComputeModeSymmetryReduced:
    """The symmetry-reduced route: mirror the cross-section, solve, project, restrict."""

    def _make_mock_mode(self, shape):
        return ModeTupleType(
            neff=1.5 + 0.1j,
            Ex=np.ones(shape, dtype=np.complex64),
            Ey=np.ones(shape, dtype=np.complex64),
            Ez=np.ones(shape, dtype=np.complex64),
            Hx=np.ones(shape, dtype=np.complex64),
            Hy=np.ones(shape, dtype=np.complex64),
            Hz=np.ones(shape, dtype=np.complex64),
        )

    def _kwargs(self, **overrides):
        # x-propagation (singleton at dim 1), 4 x 3 transverse cells.
        kwargs = dict(
            mirrored_axes=(2,),
            walls={2: 1},
            frequency=2e14,
            inv_permittivities=jnp.ones((1, 1, 4, 3)),
            inv_permeabilities=1.0,
            resolution=1e-8,
            object_name="modesrc",
        )
        kwargs.update(overrides)
        return kwargs

    def test_bend_about_a_mirrored_axis_raises(self):
        # The conformal bend transform scales the index linearly across bend_axis, so the mirrored
        # cross-section is not symmetric about a plane normal to it and the reduced run cannot
        # represent the mode. Rejected before any solve.
        with pytest.raises(ValueError, match="bends about the z-axis"):
            compute_mode_symmetry_reduced(**self._kwargs(bend_radius=5e-6, bend_axis=2))

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_bend_about_the_other_transverse_axis_is_allowed(self, mock_normalize, mock_wrapper):
        # A bend leaves the axis it does not bend about mirror-symmetric, so mirroring that one is
        # consistent: the pair (mirror z, bend y) is fine, unlike (mirror z, bend z) above.
        mock_wrapper.return_value = [self._make_mock_mode((4, 6))]
        mock_normalize.side_effect = lambda E, H, axis, area_weights=None: (E, H)

        mode_E, mode_H, _neff = compute_mode_symmetry_reduced(**self._kwargs(bend_radius=5e-6, bend_axis=1))

        assert mode_E.shape == (3, 1, 4, 3)  # solved on the mirrored plane, restricted to the kept half
        assert mode_H.shape == (3, 1, 4, 3)

    @patch("fdtdx.core.physics.modes.tidy3d_mode_computation_wrapper")
    @patch("fdtdx.core.physics.modes.normalize_by_poynting_flux")
    def test_survives_jit(self, mock_normalize, mock_wrapper):
        # A mode source or mode-overlap detector overlapping a Device solves its mode inside
        # apply_params, which callers trace. The parity residual must therefore not be concretized:
        # its diagnostics are skipped under tracing instead.
        mock_wrapper.return_value = [self._make_mock_mode((4, 6))]
        mock_normalize.side_effect = lambda E, H, axis, area_weights=None: (E, H)

        def traced(inv_permittivities):
            mode_E, _mode_H, _neff = compute_mode_symmetry_reduced(
                **self._kwargs(inv_permittivities=inv_permittivities)
            )
            return mode_E

        eager = traced(jnp.ones((1, 1, 4, 3)))
        jitted = jax.jit(traced)(jnp.ones((1, 1, 4, 3)))
        assert jitted.shape == eager.shape
        assert jnp.allclose(jitted, eager)
