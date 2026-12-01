package com.argus.agi.model

import kotlin.math.abs
import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test

class ArgusRmsNormTest {

    @Test
    fun normalizedVectorHasUnitRootMeanSquareWithinEpsilonTolerance() {
        val input = floatArrayOf(-3.0f, -1.0f, 0.5f, 2.0f, 4.0f)
        val output = FloatArray(input.size)

        ArgusRmsNorm.normalize(input, output)

        val meanSquare = output.fold(0f) { sum, value -> sum + value * value } / output.size.toFloat()
        assertTrue("RMSNorm output should have near-unit RMS.", abs(meanSquare - 1f) < 1.0e-4f)
    }

    @Test
    fun backwardMatchesFiniteDifferencesForNonUniformInput() {
        val input = floatArrayOf(-1.7f, -0.4f, 0.2f, 1.1f, 2.3f, -0.8f)
        val upstream = floatArrayOf(0.3f, -0.7f, 0.2f, 1.2f, -0.5f, 0.8f)
        val analytical = FloatArray(input.size)
        val normalized = FloatArray(input.size)
        val epsilon = 1.0e-3f

        ArgusRmsNorm.backward(input, upstream, analytical)

        for (index in input.indices) {
            val original = input[index]
            input[index] = original + epsilon
            ArgusRmsNorm.normalize(input, normalized)
            val positive = dot(normalized, upstream)

            input[index] = original - epsilon
            ArgusRmsNorm.normalize(input, normalized)
            val negative = dot(normalized, upstream)

            input[index] = original
            val numerical = (positive - negative) / (2f * epsilon)
            assertTrue(
                "Gradient mismatch at $index: analytic=${analytical[index]}, numerical=$numerical",
                abs(analytical[index] - numerical) <= 2.0e-3f
            )
        }
    }

    @Test
    fun learnableScaleGradientMatchesFiniteDifferences() {
        val input = floatArrayOf(-1.2f, -0.3f, 0.7f, 1.8f)
        val upstream = floatArrayOf(0.4f, -0.8f, 0.3f, 1.1f)
        val scale = Float16ParameterArray(input.size)
        for (index in scale.indices) {
            scale[index] = 0.7f + index * 0.2f
        }
        val inputGradient = FloatArray(input.size)
        val scaleGradient = FloatArray(input.size)
        val normalized = FloatArray(input.size)
        val epsilon = 1.0e-3f

        ArgusRmsNorm.backward(input, scale, upstream, inputGradient, scaleGradient)

        for (index in scale.indices) {
            val original = scale[index]
            scale[index] = original + epsilon
            val plusParameterValue = scale[index]
            ArgusRmsNorm.normalize(input, scale, normalized)
            val positive = dot(normalized, upstream)

            scale[index] = original - epsilon
            val minusParameterValue = scale[index]
            ArgusRmsNorm.normalize(input, scale, normalized)
            val negative = dot(normalized, upstream)

            scale[index] = original
            val representedDelta = plusParameterValue - minusParameterValue
            assertTrue("FP16 scale perturbation must be representable.", representedDelta > 0f)
            val numerical = (positive - negative) / representedDelta
            assertTrue(
                "Scale gradient mismatch at $index: analytic=${scaleGradient[index]}, numerical=$numerical",
                abs(scaleGradient[index] - numerical) <= 3.0e-3f
            )
        }
    }

    @Test
    fun rejectsMismatchedTensorShapes() {
        assertThrows(IllegalArgumentException::class.java) {
            ArgusRmsNorm.normalize(floatArrayOf(1f, 2f), FloatArray(1))
        }
        assertThrows(IllegalArgumentException::class.java) {
            ArgusRmsNorm.backward(
                input = floatArrayOf(1f, 2f),
                outputGradient = floatArrayOf(1f, 2f),
                inputGradient = FloatArray(1)
            )
        }
    }

    @Test
    fun zeroInputRemainsFinite() {
        val output = FloatArray(4)
        val gradient = FloatArray(4)

        ArgusRmsNorm.normalize(FloatArray(4), output)
        ArgusRmsNorm.backward(
            input = FloatArray(4),
            outputGradient = floatArrayOf(1f, -2f, 3f, -4f),
            inputGradient = gradient
        )

        assertTrue(output.all { value -> value.isFinite() })
        assertTrue(gradient.all { value -> value.isFinite() })
        assertEquals(0f, output.sum(), 0f)
    }

    private fun dot(left: FloatArray, right: FloatArray): Float {
        var result = 0f
        for (index in left.indices) {
            result += left[index] * right[index]
        }
        return result
    }
}
