package com.argus.agi.model

import kotlin.math.sqrt

/**
 * Scale-free RMSNorm used by Argus pre-normalized Transformer blocks.
 *
 * The first implementation deliberately has no learned affine vector. This keeps the
 * normalization contract tensor-free while the forward/backward and checkpoint lineage
 * are validated on CPU and Vulkan-backed projection paths.
 */
internal object ArgusRmsNorm {

    const val DEFAULT_EPSILON: Float = 1.0e-5f

    fun normalize(
        input: FloatArray,
        output: FloatArray,
        epsilon: Float = DEFAULT_EPSILON
    ) {
        require(input.isNotEmpty()) { "RMSNorm input must not be empty." }
        require(output.size == input.size) { "RMSNorm output shape must match its input." }
        require(epsilon.isFinite() && epsilon > 0f) {
            "RMSNorm epsilon must be finite and positive."
        }

        var meanSquare = 0f
        for (value in input) {
            meanSquare += value * value
        }
        meanSquare /= input.size.toFloat()

        val inverseRootMeanSquare = 1f / sqrt(meanSquare + epsilon)
        for (index in input.indices) {
            output[index] = input[index] * inverseRootMeanSquare
        }
    }

    /**
     * Applies the exact vector-Jacobian product for scale-free RMSNorm.
     *
     * y = x * (mean(x²) + epsilon)^(-1/2)
     * dx = dy * inverseRms - x * inverseRms³ * mean(dy * x)
     */
    fun backward(
        input: FloatArray,
        outputGradient: FloatArray,
        inputGradient: FloatArray,
        epsilon: Float = DEFAULT_EPSILON
    ) {
        require(input.isNotEmpty()) { "RMSNorm input must not be empty." }
        require(outputGradient.size == input.size) {
            "RMSNorm output-gradient shape must match its input."
        }
        require(inputGradient.size == input.size) {
            "RMSNorm input-gradient shape must match its input."
        }
        require(epsilon.isFinite() && epsilon > 0f) {
            "RMSNorm epsilon must be finite and positive."
        }

        var meanSquare = 0f
        var gradientInputDot = 0f
        for (index in input.indices) {
            val value = input[index]
            meanSquare += value * value
            gradientInputDot += outputGradient[index] * value
        }
        meanSquare /= input.size.toFloat()

        val inverseRootMeanSquare = 1f / sqrt(meanSquare + epsilon)
        val correction = gradientInputDot / input.size.toFloat() *
            inverseRootMeanSquare * inverseRootMeanSquare * inverseRootMeanSquare

        for (index in input.indices) {
            inputGradient[index] =
                outputGradient[index] * inverseRootMeanSquare - input[index] * correction
        }
    }
}
