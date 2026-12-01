package com.argus.agi.model

import kotlin.math.sqrt

/**
 * Learnable RMSNorm used by Argus pre-normalized Transformer blocks.
 *
 * Model parameters are stored in FP16 while gradients and optimizer moments remain FP32.
 * Scale gradients are accumulated into the caller-provided buffer across sequence rows.
 */
internal object ArgusRmsNorm {

    const val DEFAULT_EPSILON: Float = 1.0e-5f

    fun normalize(
        input: FloatArray,
        output: FloatArray,
        epsilon: Float = DEFAULT_EPSILON
    ) {
        normalizeInternal(input, scale = null, output = output, epsilon = epsilon)
    }

    fun normalize(
        input: FloatArray,
        scale: Float16ParameterArray,
        output: FloatArray,
        epsilon: Float = DEFAULT_EPSILON
    ) {
        normalizeInternal(input, scale, output, epsilon)
    }

    private fun normalizeInternal(
        input: FloatArray,
        scale: Float16ParameterArray?,
        output: FloatArray,
        epsilon: Float
    ) {
        require(input.isNotEmpty()) { "RMSNorm input must not be empty." }
        require(output.size == input.size) { "RMSNorm output shape must match its input." }
        require(scale == null || scale.size == input.size) {
            "RMSNorm scale shape must match its input."
        }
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
            val normalized = input[index] * inverseRootMeanSquare
            output[index] = normalized * (scale?.get(index) ?: 1f)
        }
    }

    /**
     * Applies the exact input vector-Jacobian product for RMSNorm.
     *
     * For learned scale gamma, the input derivative is computed with dy * gamma:
     * dx = dy * gamma * inverseRms - x * inverseRms³ * mean(dy * gamma * x).
     */
    fun backward(
        input: FloatArray,
        outputGradient: FloatArray,
        inputGradient: FloatArray,
        epsilon: Float = DEFAULT_EPSILON
    ) {
        backwardInternal(
            input = input,
            scale = null,
            outputGradient = outputGradient,
            inputGradient = inputGradient,
            scaleGradient = null,
            epsilon = epsilon
        )
    }

    /**
     * Backpropagates through RMSNorm and accumulates the learned scale gradient.
     * [scaleGradient] is additive so callers can aggregate across tokens in one pass.
     */
    fun backward(
        input: FloatArray,
        scale: Float16ParameterArray,
        outputGradient: FloatArray,
        inputGradient: FloatArray,
        scaleGradient: FloatArray,
        epsilon: Float = DEFAULT_EPSILON
    ) {
        backwardInternal(
            input = input,
            scale = scale,
            outputGradient = outputGradient,
            inputGradient = inputGradient,
            scaleGradient = scaleGradient,
            epsilon = epsilon
        )
    }

    private fun backwardInternal(
        input: FloatArray,
        scale: Float16ParameterArray?,
        outputGradient: FloatArray,
        inputGradient: FloatArray,
        scaleGradient: FloatArray?,
        epsilon: Float
    ) {
        require(input.isNotEmpty()) { "RMSNorm input must not be empty." }
        require(outputGradient.size == input.size) {
            "RMSNorm output-gradient shape must match its input."
        }
        require(inputGradient.size == input.size) {
            "RMSNorm input-gradient shape must match its input."
        }
        require(scale == null || scale.size == input.size) {
            "RMSNorm scale shape must match its input."
        }
        require(scaleGradient == null || scaleGradient.size == input.size) {
            "RMSNorm scale-gradient shape must match its input."
        }
        require(epsilon.isFinite() && epsilon > 0f) {
            "RMSNorm epsilon must be finite and positive."
        }

        var meanSquare = 0f
        var effectiveGradientDot = 0f
        for (index in input.indices) {
            val value = input[index]
            val effectiveGradient = outputGradient[index] * (scale?.get(index) ?: 1f)
            meanSquare += value * value
            effectiveGradientDot += effectiveGradient * value
        }
        meanSquare /= input.size.toFloat()

        val inverseRootMeanSquare = 1f / sqrt(meanSquare + epsilon)
        val correction = effectiveGradientDot / input.size.toFloat() *
            inverseRootMeanSquare * inverseRootMeanSquare * inverseRootMeanSquare

        for (index in input.indices) {
            val normalized = input[index] * inverseRootMeanSquare
            val effectiveGradient = outputGradient[index] * (scale?.get(index) ?: 1f)
            inputGradient[index] = effectiveGradient * inverseRootMeanSquare - input[index] * correction
            if (scaleGradient != null) {
                scaleGradient[index] += outputGradient[index] * normalized
            }
        }
    }
}
