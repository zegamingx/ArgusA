package com.argus.agi.model

import android.content.Context
import com.argus.agi.backend.ComputeBackend
import com.argus.agi.backend.ComputeBackendKind
import android.util.Log
import com.argus.agi.diagnostics.ArgusDiagnosticBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.BufferedInputStream
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import java.nio.file.StandardCopyOption
import java.security.MessageDigest
import java.util.zip.CRC32
import java.util.zip.CheckedOutputStream
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt
import kotlin.random.Random

internal data class GenerationTokenWindow(
    val promptTokenLimit: Int,
    val outputTokenLimit: Int
)

data class BenchmarkResult(
    val tokensPerSecond: Float,
    val latencyMsPerToken: Float,
    val memoryUsageMb: Float,
    val testTokensEvaluated: Int,
    val totalTimeMs: Long
)

data class EngineConfig(
    val dModel: Int = 128,
    val nHeads: Int = 4,
    val dFf: Int = 384,
    val maxSeqLen: Int = 128,
    val loraRank: Int = 4,
    val layerCount: Int = 1,
    val isFullTrainingEnabled: Boolean = true,
    val tokenizerConfig: TokenizerConfig = TokenizerConfig(),
    val modelTier: ArgusDeviceModelTier = ArgusDeviceModelTier.COMPACT,
    val trainingBatchSize: Int = modelTier.defaultTrainingBatchSize,
    val gradientAccumulationEnabled: Boolean = true,
    val initialVocabularyCapacity: Int = tokenizerConfig.maxVocabularySize,
    val positionEncoding: ArgusPositionEncodingKind = ArgusPositionEncodingKind.ROTARY,
    val normalizationKind: ArgusNormalizationKind = ArgusNormalizationKind.PRE_RMS_NORM
) {
    init {
        require(dModel > 0) { "dModel must be positive." }
        require(positionEncoding == ArgusPositionEncodingKind.ROTARY) {
            "The executable engine implements rotary position embeddings only; " +
                "the fixed sinusoidal table belongs to the retired v1 architecture."
        }
        require(normalizationKind == ArgusNormalizationKind.PRE_RMS_NORM) {
            "The executable engine currently supports Pre-RMSNorm only."
        }
        require(nHeads > 0 && dModel % nHeads == 0) {
            "nHeads must be positive and divide dModel evenly."
        }
        require(dFf > 0) { "dFf must be positive." }
        require(maxSeqLen >= 2) { "maxSeqLen must be at least 2." }
        require(loraRank in 1..dModel) {
            "loraRank must be between one and dModel."
        }
        require(layerCount in 1..32) {
            "layerCount must be between 1 and 32."
        }
        require(trainingBatchSize in 1..8) {
            "Training batch size must be between 1 and 8."
        }
        require(initialVocabularyCapacity > 0) {
            "Initial vocabulary capacity must be positive."
        }
        require(initialVocabularyCapacity <= tokenizerConfig.maxVocabularySize) {
            "Initial vocabulary capacity cannot exceed the tokenizer's configured maximum."
        }

        // FP16 parameter storage with FP32 gradients and AdamW state.
        val hidden = dModel.toLong()
        val feedForward = dFf.toLong()
        val estimatedArchitecture = ArgusArchitectureConfig(
            layerCount = layerCount,
            hiddenSize = dModel,
            attentionHeadCount = nHeads,
            feedForwardSize = dFf,
            vocabularySize = initialVocabularyCapacity,
            contextLength = maxSeqLen,
            adapterRank = loraRank,
            positionEncodingKind = positionEncoding,
            normalizationKind = normalizationKind
        )
        val parameterBreakdown = ArgusArchitectureParameterEstimator
            .estimate(estimatedArchitecture)
        val parameterCount = parameterBreakdown.totalTrainableParameters
        val trainingFloorBytes = if (gradientAccumulationEnabled) {
            TrainingMemoryPlanner.minimumAccumulatedTrainingStateBytes(parameterCount)
        } else {
            TrainingMemoryPlanner.minimumTrainingStateBytes(parameterCount)
        }
        // Rotary embeddings keep no resident position table, so the estimator
        // reports zero fixed position elements for the current architecture
        // and no heap is reserved for one.
        val positionBufferBytes = Math.multiplyExact(
            parameterBreakdown.fixedPositionBufferElements,
            Float.SIZE_BYTES.toLong()
        )
        val attentionScratchBytes = Math.multiplyExact(
            Math.multiplyExact(
                Math.multiplyExact(nHeads.toLong(), maxSeqLen.toLong()),
                maxSeqLen.toLong()
            ),
            Float.SIZE_BYTES.toLong()
        )
        val minimumRuntimeBytes = Math.addExact(
            Math.addExact(trainingFloorBytes, positionBufferBytes),
            attentionScratchBytes
        )
        val safeHeapBudgetBytes = Runtime.getRuntime().maxMemory().toDouble() * 0.7
        require(minimumRuntimeBytes.toDouble() <= safeHeapBudgetBytes) {
            "The FP16/FP32 engine configuration exceeds the safe app-heap budget."
        }
        require(Math.multiplyExact(hidden, feedForward) <= Int.MAX_VALUE.toLong()) {
            "Feed-forward tensor dimensions exceed JVM array limits."
        }
        require(Math.multiplyExact(hidden, hidden) <= Int.MAX_VALUE.toLong()) {
            "Attention tensor dimensions exceed JVM array limits."
        }
    }

    val architectureLabel: String
        get() = "${modelTier.displayName} (${layerCount}L, d_model $dModel, d_ff $dFf, " +
            "context $maxSeqLen, LoRA rank $loraRank, batch $trainingBatchSize)"

    companion object {
        /**
         * Selects a fresh model shape from stable device capacity, not volatile free RAM.
         * Existing checkpoint configurations are resolved separately before engine creation.
         */
        fun forDevice(
            totalRamGb: Int,
            maxHeapMb: Long,
            availableRamGb: Float = totalRamGb.toFloat(),
            cpuCores: Int = Runtime.getRuntime().availableProcessors().coerceAtLeast(1),
            vulkanSupported: Boolean = true
        ): EngineConfig {
            val profile = ArgusDeviceModelPolicy.select(
                totalRamGb = totalRamGb,
                maxHeapMb = maxHeapMb,
                availableRamGb = availableRamGb,
                cpuCores = cpuCores,
                vulkanSupported = vulkanSupported
            )
            val tier = profile.tier
            val shape = selectExecutableShape(
                targetParameters = profile.targetParameterCount,
                tier = tier
            )
            val tokenizerConfig = TokenizerConfig(maxVocabularySize = tier.vocabularyCapacity)
            return EngineConfig(
                dModel = shape.dModel,
                nHeads = shape.nHeads,
                dFf = shape.dFf,
                maxSeqLen = shape.contextLength,
                loraRank = shape.loraRank,
                layerCount = shape.layerCount,
                tokenizerConfig = tokenizerConfig,
                modelTier = tier,
                trainingBatchSize = profile.trainingBatchSize,
                initialVocabularyCapacity = tier.vocabularyCapacity
            )
        }

        private data class ExecutableShape(
            val dModel: Int,
            val nHeads: Int,
            val dFf: Int,
            val layerCount: Int,
            val loraRank: Int,
            val contextLength: Int,
            val parameterCount: Long
        )

        /**
         * SwiGLU parameter-matched feed-forward size. A GELU FFN reaches its
         * reference parameter count with two projections at 4 * d_model; SwiGLU
         * has three projections (gate, up, down), so the matched width is
         * (2/3) * 4 * d_model = 8/3 * d_model, rounded up to a multiple of 64
         * for tensor alignment. The parameter budget this frees is spent by the
         * shape selector on additional layers instead of an over-wide FFN.
         */
        private fun swigluFeedForwardSize(hiddenSize: Int): Int {
            val matched = (8L * hiddenSize + 2L) / 3L
            return ((matched + 63L) / 64L * 64L).toInt()
        }

        /**
         * Selects a real device-tier architecture using its configured vocabulary.
         * Hidden size and head count are fixed per tier; the SwiGLU feed-forward
         * size is parameter-matched from the hidden size (see
         * [swigluFeedForwardSize]): d_model 128 -> d_ff 384, 192 -> 512,
         * 256 -> 704.
         */
        private fun selectExecutableShape(
            targetParameters: Long,
            tier: ArgusDeviceModelTier
        ): ExecutableShape {
            val candidates = ArrayList<ExecutableShape>()
            val dimensions = when (tier) {
                ArgusDeviceModelTier.COMPACT -> Pair(128, 4)
                ArgusDeviceModelTier.BALANCED -> Pair(128, 4)
                ArgusDeviceModelTier.PERFORMANCE -> Pair(192, 8)
                ArgusDeviceModelTier.FLAGSHIP -> Pair(256, 8)
            }
            val hidden = dimensions.first
            val feedForward = swigluFeedForwardSize(hidden)
            val heads = dimensions.second
            val rank = if (
                tier == ArgusDeviceModelTier.PERFORMANCE ||
                tier == ArgusDeviceModelTier.FLAGSHIP
            ) 8 else 4
            val contextLength = when (tier) {
                ArgusDeviceModelTier.COMPACT -> 128
                ArgusDeviceModelTier.BALANCED -> 256
                ArgusDeviceModelTier.PERFORMANCE -> 320
                ArgusDeviceModelTier.FLAGSHIP -> 384
            }

            for (layers in 1..32) {
                val architecture = ArgusArchitectureConfig(
                    layerCount = layers,
                    hiddenSize = hidden,
                    attentionHeadCount = heads,
                    feedForwardSize = feedForward,
                    vocabularySize = tier.vocabularyCapacity,
                    contextLength = contextLength,
                    adapterRank = rank,
                    positionEncodingKind = ArgusPositionEncodingKind.ROTARY
                )
                val parameterCount = ArgusArchitectureParameterEstimator
                    .estimate(architecture)
                    .totalTrainableParameters
                if (parameterCount <= targetParameters) {
                    candidates += ExecutableShape(
                        dModel = hidden,
                        nHeads = heads,
                        dFf = feedForward,
                        layerCount = layers,
                        loraRank = rank,
                        contextLength = contextLength,
                        parameterCount = parameterCount
                    )
                }
            }

            return candidates.maxByOrNull(ExecutableShape::parameterCount)
                ?: throw IllegalArgumentException(
                    "The available budget cannot fit the minimum ${tier.displayName} architecture."
                )
        }
    }
}

/** Aggregate next-token loss and the exact number of scored validation targets. */
data class LossEvaluation(
    val meanLoss: Float,
    val targetCount: Int,
    val evaluatedDocumentCount: Int,
    val scoredUtf8ByteCount: Long = 0L
)

/**
 * Normalizes summed next-token negative log-likelihood by the original UTF-8 byte count.
 * This makes held-out scores comparable across tokenizers with different token counts.
 */
internal object TokenizerEvaluationMetrics {
    fun addScoredDocumentBytes(
        accumulatedBytes: Long,
        evaluation: LossEvaluation
    ): Long {
        if (evaluation.targetCount <= 0 || !evaluation.meanLoss.isFinite()) {
            return accumulatedBytes
        }
        require(evaluation.scoredUtf8ByteCount >= 0L) {
            "Scored UTF-8 byte counts cannot be negative."
        }
        return Math.addExact(accumulatedBytes, evaluation.scoredUtf8ByteCount)
    }

    fun bitsPerByte(totalNegativeLogLikelihood: Double, utf8ByteCount: Long): Float {
        if (
            !totalNegativeLogLikelihood.isFinite() ||
            totalNegativeLogLikelihood < 0.0 ||
            utf8ByteCount <= 0L
        ) {
            return Float.NaN
        }
        return (totalNegativeLogLikelihood / (ln(2.0) * utf8ByteCount)).toFloat()
    }
}

/** Result of a corpus-driven tokenizer vocabulary update. */
data class TokenizerTrainingResult(
    val previousVocabularySize: Int,
    val vocabularySize: Int,
    val tokensAdded: Int,
    val previousMergeCount: Int,
    val mergeCount: Int
)

/** Exact accounting for one text passed through the neural optimizer. */
data class NeuralTrainingStepResult(
    val loss: Float,
    val inputTokenCount: Int,
    val predictionTargetCount: Int,
    val contextWindowCount: Int,
    val optimizerUpdateCount: Int,
    val vocabularySize: Int
)

/** Metrics for one real optimizer update over a serial micro-batch of independent samples. */
data class NeuralTrainingBatchResult(
    val samples: List<NeuralTrainingStepResult>,
    val optimizerUpdateCount: Int,
    val totalPredictionTargetCount: Int
)

internal data class GradientCheckResult(
    val parameterName: String,
    val parameterIndex: Int,
    val meanLoss: Float,
    val analyticalGradient: Float,
    val numericalGradient: Float,
    val absoluteError: Float,
    val relativeError: Float
)

/**
 * Argus-native on-device causal Transformer with configurable SwiGLU blocks and Q/V LoRA.
 * Supports full-parameter backpropagation, serial micro-batch gradient accumulation,
 * AdamW updates, and Argus-owned checkpoint serialization.
 */
class ArgusNeuralEngine private constructor(
    private val context: Context,
    val config: EngineConfig = EngineConfig(),
    private val computeBackend: ComputeBackend = VulkanTrainingBackend
) {

    val tokenizer = Tokenizer(config.tokenizerConfig)

    // =====================================================================
    // Dynamic Architecture Dimensions (Sesuai Hardware Tier Terpilih)
    // =====================================================================
    val dModel = config.dModel
    val nHeads = config.nHeads
    val headDim = dModel / nHeads
    val dFf = config.dFf
    val maxSeqLen = config.maxSeqLen
    val loraRank = config.loraRank
    val layerCount = config.layerCount
    val isFullTrainingEnabled = config.isFullTrainingEnabled

    @Volatile
    private var checkpointStateVerified = false

    @Volatile
    private var checkpointRestoreBlocked = false

    @Volatile
    private var activeCheckpointFormat = ModelCheckpointFormat.ARG6

    @Volatile
    private var checkpointOptimizerConfigurationFingerprint: String? = null

    @Volatile
    private var persistedTokenizerArtifactFingerprint: String? = null

    /** Serializes checkpoint verification and tokenizer sidecar publication. */
    private val checkpointSaveLock = Any()

    /**
     * True only after an existing checkpoint has been fully restored or a new
     * checkpoint has been atomically written and verified on local storage.
     */
    val isCheckpointStateVerified: Boolean
        get() = checkpointStateVerified

    /** True while an existing checkpoint has failed restoration and must not be overwritten. */
    val isCheckpointRestoreBlocked: Boolean
        get() = checkpointRestoreBlocked

    /**
     * Computes the full checkpoint file identity after independent read-back validation.
     * The bounded streaming read avoids materializing model-sized checkpoint files in memory.
     */
    internal fun checkpointFileSha256Fingerprint(): String = synchronized(modelLock) {
        check(checkpointStateVerified && !checkpointRestoreBlocked) {
            "A verified, recoverable checkpoint is required before computing its file identity."
        }
        val file = File(context.filesDir, "argus_model_weights.bin")
        check(file.isFile) {
            "The committed model checkpoint is missing."
        }
        val digest = MessageDigest.getInstance("SHA-256")
        BufferedInputStream(FileInputStream(file)).use { input ->
            val buffer = ByteArray(TENSOR_WRITE_BUFFER_BYTES)
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        digest.digest().joinToString(separator = "") { byte ->
            "%02x".format(java.util.Locale.ROOT, byte.toInt() and 0xFF)
        }
    }

    val optimizerStep: Int
        get() = synchronized(modelLock) { adamStep }

    /**
     * Captures the exact active architecture, tokenizer, optimizer progress and
     * checkpoint verification state without exposing mutable engine arrays.
     */
    internal fun snapshotModelState(): ModelState = synchronized(modelLock) {
        val tokenizerConfig = tokenizer.config
        ModelState(
            identity = ModelStateIdentity(
                architecture = architectureConfig,
                tokenizer = TokenizerModelState(
                    schemaVersion = tokenizerConfig.schemaVersion,
                    algorithm = tokenizerConfig.algorithm,
                    maximumVocabularySize = tokenizerConfig.maxVocabularySize,
                    maxTokenLength = tokenizerConfig.maxTokenLength,
                    vocabularySize = tokenizer.vocabSize,
                    snapshotFingerprint = tokenizer.snapshotFingerprint()
                )
            ),
            optimizerStep = adamStep,
            checkpointFormat = activeCheckpointFormat,
            checkpointVerified = checkpointStateVerified,
            optimizerConfiguration = optimizerConfig.identity,
            checkpointOptimizerConfigurationFingerprint = checkpointOptimizerConfigurationFingerprint
        )
    }

    /** The backend contract used by training planning and state lifecycle operations. */
    internal val runtimeComputeBackend: ComputeBackend
        get() = computeBackend

    val optimizerBackend: String
        get() = VulkanTrainingBackend.currentBackend
    val isVulkanRuntimeReady: Boolean
        get() = computeBackend.kind == ComputeBackendKind.VULKAN && computeBackend.isReady
    val computeBackendStatus: StateFlow<String>
        get() = VulkanTrainingBackend.runtimeStatus
    val vulkanInitializationProgress: StateFlow<VulkanInitializationProgress>
        get() = VulkanTrainingBackend.initializationProgress
    val vulkanDeviceCapabilities: StateFlow<VulkanDeviceCapabilities?>
        get() = VulkanTrainingBackend.deviceCapabilities
    val vulkanGpuPerformanceMetrics: StateFlow<VulkanGpuPerformanceMetrics>
        get() = VulkanTrainingBackend.gpuPerformanceMetrics
    val vulkanModelTensorResidencyReady: StateFlow<Boolean>
        get() = VulkanTrainingBackend.modelTensorResidencyReady

    fun initializeOptionalVulkanRuntime(): Boolean {
        if (computeBackend.kind != ComputeBackendKind.VULKAN) return false
        val runtimeReady = computeBackend.initializeAfterModelReady()
        if (!runtimeReady) return false
        if (computeBackend === VulkanTrainingBackend) {
            synchronizeVulkanModelTensorResidency("model initialization")
        }
        return true
    }

    fun releaseVulkanTensorResidencyForMemoryPressure(): Boolean =
        computeBackend.releaseDeviceResourcesForMemoryPressure()

    fun resumeVulkanTensorResidencyAfterForeground() {
        computeBackend.resumeDeviceResourcesAfterForeground()
    }

    fun resetOptionalVulkanRuntimeForRetry() {
        computeBackend.resetForRetry()
    }

    /**
     * Automatic, bounded Vulkan recovery for an active training session
     * (AGENTS.md §5.2): when a dispatch failure has latched the verified Vulkan
     * runtime off, rebuild it through the normal reset/initialization path —
     * which re-synchronizes model tensor residency from the authoritative host
     * state — once the recovery policy's backoff releases an attempt. Model
     * parameters, optimizer state, and training progress live on the host and
     * are never reset by a backend transition. Returns true only when an
     * attempt ran and the runtime is verified again.
     */
    internal fun attemptAutomaticVulkanRecovery(
        nowMillis: Long = System.currentTimeMillis()
    ): Boolean {
        if (computeBackend !== VulkanTrainingBackend) return false
        if (VulkanTrainingBackend.automaticRecoveryDecision(nowMillis) !=
            VulkanRuntimeRecoveryPolicy.Decision.ATTEMPT
        ) {
            return false
        }
        VulkanTrainingBackend.onAutomaticRecoveryAttemptStarted()
        resetOptionalVulkanRuntimeForRetry()
        val recovered = initializeOptionalVulkanRuntime()
        VulkanTrainingBackend.recordAutomaticRecoveryOutcome(nowMillis, recovered)
        return recovered
    }

    private fun synchronizeVulkanModelTensorResidency(reason: String) {
        if (!VulkanTrainingBackend.isFp16ComputeAvailable &&
            !VulkanTrainingBackend.isResidentActivationLinearAvailable) {
            return
        }
        val synchronized = VulkanTrainingBackend.synchronizeModelTensorResidency(
            currentNamedParameterTensors()
        )
        if (!synchronized) {
            ArgusDiagnosticBridge.warning(TAG,
                "Complete FP16 model residency was not established after $reason; " +
                    "the verified FP32 Vulkan path or Kotlin CPU fallback remains active."
            )
        }
    }

    val checkpointInterval: Int
        get() = CHECKPOINT_INTERVAL
    private val scale = 1.0f / sqrt(headDim.toFloat())

    private var vocabCap = max(tokenizer.vocabSize + 32, config.initialVocabularyCapacity)

    // Embeddings and trainable weights use FP16; activations and optimizer state remain FP32.
    // Position is not stored: rotary embeddings rotate attention queries and
    // keys in place, so the retired fixed sinusoidal table no longer exists.
    private var wEmbed = Float16ParameterArray(vocabCap * dModel)

    // LM Output Head
    private var wHead = Float16ParameterArray(vocabCap * dModel)
    internal val finalNormScale = Float16ParameterArray(dModel)

    // LM and Embedding Optimizer Moments
    private var mHead = FloatArray(vocabCap * dModel)
    private var vHead = FloatArray(vocabCap * dModel)
    private var mEmbed = FloatArray(vocabCap * dModel)
    private var vEmbed = FloatArray(vocabCap * dModel)
    private val mFinalNormScale = FloatArray(dModel)
    private val vFinalNormScale = FloatArray(dModel)

    internal class TransformerBlock(
        val layerIndex: Int,
        dModel: Int,
        dFf: Int,
        loraRank: Int
    ) {
        val wQ = Float16ParameterArray(dModel * dModel)
        val wK = Float16ParameterArray(dModel * dModel)
        val wV = Float16ParameterArray(dModel * dModel)
        val wO = Float16ParameterArray(dModel * dModel)

        val loraQa = Float16ParameterArray(dModel * loraRank)
        val loraQb = Float16ParameterArray(loraRank * dModel)
        val loraVa = Float16ParameterArray(dModel * loraRank)
        val loraVb = Float16ParameterArray(loraRank * dModel)

        val wGate = Float16ParameterArray(dModel * dFf)
        val wUp = Float16ParameterArray(dModel * dFf)
        val wDown = Float16ParameterArray(dFf * dModel)
        val attentionNormScale = Float16ParameterArray(dModel)
        val feedForwardNormScale = Float16ParameterArray(dModel)

        val mAttentionNormScale = FloatArray(dModel)
        val vAttentionNormScale = FloatArray(dModel)
        val mFeedForwardNormScale = FloatArray(dModel)
        val vFeedForwardNormScale = FloatArray(dModel)

        val mWQ = FloatArray(dModel * dModel)
        val vWQ = FloatArray(dModel * dModel)
        val mWK = FloatArray(dModel * dModel)
        val vWK = FloatArray(dModel * dModel)
        val mWV = FloatArray(dModel * dModel)
        val vWV = FloatArray(dModel * dModel)
        val mWO = FloatArray(dModel * dModel)
        val vWO = FloatArray(dModel * dModel)

        val mLoraQa = FloatArray(dModel * loraRank)
        val vLoraQa = FloatArray(dModel * loraRank)
        val mLoraQb = FloatArray(loraRank * dModel)
        val vLoraQb = FloatArray(loraRank * dModel)
        val mLoraVa = FloatArray(dModel * loraRank)
        val vLoraVa = FloatArray(dModel * loraRank)
        val mLoraVb = FloatArray(loraRank * dModel)
        val vLoraVb = FloatArray(loraRank * dModel)

        val mWGate = FloatArray(dModel * dFf)
        val vWGate = FloatArray(dModel * dFf)
        val mWUp = FloatArray(dModel * dFf)
        val vWUp = FloatArray(dModel * dFf)
        val mWDown = FloatArray(dFf * dModel)
        val vWDown = FloatArray(dFf * dModel)
    }

    internal val blocks: Array<TransformerBlock> = Array(layerCount) { layerIndex ->
        TransformerBlock(layerIndex, dModel, dFf, loraRank)
    }

    // Layer 0 delegates for compatibility & single-layer callers
    val wQ get() = blocks[0].wQ
    val wK get() = blocks[0].wK
    val wV get() = blocks[0].wV
    val wO get() = blocks[0].wO
    val loraQa get() = blocks[0].loraQa
    val loraQb get() = blocks[0].loraQb
    val loraVa get() = blocks[0].loraVa
    val loraVb get() = blocks[0].loraVb
    val wGate get() = blocks[0].wGate
    val wUp get() = blocks[0].wUp
    val wDown get() = blocks[0].wDown

    val mWQ get() = blocks[0].mWQ
    val vWQ get() = blocks[0].vWQ
    val mWK get() = blocks[0].mWK
    val vWK get() = blocks[0].vWK
    val mWV get() = blocks[0].mWV
    val vWV get() = blocks[0].vWV
    val mWO get() = blocks[0].mWO
    val vWO get() = blocks[0].vWO
    val mLoraQa get() = blocks[0].mLoraQa
    val vLoraQa get() = blocks[0].vLoraQa
    val mLoraQb get() = blocks[0].mLoraQb
    val vLoraQb get() = blocks[0].vLoraQb
    val mLoraVa get() = blocks[0].mLoraVa
    val vLoraVa get() = blocks[0].vLoraVa
    val mLoraVb get() = blocks[0].mLoraVb
    val vLoraVb get() = blocks[0].vLoraVb
    val mWGate get() = blocks[0].mWGate
    val vWGate get() = blocks[0].vWGate
    val mWUp get() = blocks[0].mWUp
    val vWUp get() = blocks[0].vWUp
    val mWDown get() = blocks[0].mWDown
    val vWDown get() = blocks[0].vWDown

    private var adamStep = 0
    private val optimizerConfig = OptimizerConfig.DEFAULT

    // Reusable scratch buffer untuk attention weights
    private val attnWeightsCache: Array<Array<FloatArray>> =
        Array(nHeads) { Array(maxSeqLen) { FloatArray(maxSeqLen) } }

    private val modelLock = Any()

    private class BatchGradientAccumulator(
        val gradients: Array<FloatArray>,
        var resident: VulkanResidentGradientAccumulator? = null
    ) {
        var targetCount: Int = 0
    }

    private data class GradientProbe(
        val parameterName: String,
        var parameterIndex: Int,
        var analyticalGradient: Float = Float.NaN
    )

    private data class PolicyGradientObjective(
        val behaviorLogProbabilities: FloatArray,
        val advantage: Float,
        val clipEpsilon: Float,
        val klCoefficient: Float,
        val temperature: Float
    )

    companion object {
        private const val TAG = "ArgusNeuralEngine"
        private const val MAGIC_0 = 0x41.toByte()  // 'A'
        private const val MAGIC_1 = 0x52.toByte()  // 'R'
        private const val MAGIC_2 = 0x47.toByte()  // 'G'
        private const val MAGIC_5 = 0x35.toByte()  // '5'
        private const val MAGIC_6 = 0x36.toByte()  // '6'
        private const val ARG5_HEADER_SIZE = 96
        private val ARG5_CHECKPOINT_VERSION = ModelCheckpointFormat.ARG5.version
        private val ARG6_CHECKPOINT_VERSION = ModelCheckpointFormat.ARG6.version
        private const val CHECKPOINT_CHECKSUM_OFFSET = 88
        private const val ARG6_OPTIMIZER_FINGERPRINT_FLAG = 1
        private const val TOKENIZER_FINGERPRINT_BYTES = 32
        private const val FLOAT32_TENSOR_TYPE = 1
        private const val TENSOR_WRITE_BUFFER_BYTES = 64 * 1024
        private const val CHECKPOINT_INTERVAL = 8

        /**
         * Reserves output positions inside the fixed context window instead of letting
         * a long prompt consume every position and silently truncate generation.
         */
        internal fun resolveGenerationTokenWindow(
            maxSequenceLength: Int,
            requestedNewTokens: Int
        ): GenerationTokenWindow {
            require(maxSequenceLength > 1) {
                "Generation requires a context window of at least two tokens."
            }

            val outputTokenLimit = requestedNewTokens.coerceIn(0, maxSequenceLength - 1)
            val promptTokenLimit = maxSequenceLength - maxOf(outputTokenLimit, 1)
            return GenerationTokenWindow(
                promptTokenLimit = promptTokenLimit,
                outputTokenLimit = outputTokenLimit
            )
        }

        /**
         * Builds the assistant prefix used for ordinary completion or reasoning generation.
         * Reasoning mode starts at the dedicated THINK token so the model is prompted with
         * the same serialized sequence used by reasoning training examples.
         */
        internal fun formatGenerationPrompt(prompt: String, reasoningMode: Boolean): String {
            val assistantPrompt = when {
                prompt.endsWith(Tokenizer.THINK_START) -> prompt
                prompt.contains(Tokenizer.USER_TOKEN) &&
                    prompt.endsWith(Tokenizer.ASSISTANT_TOKEN) -> prompt
                prompt.contains(Tokenizer.USER_TOKEN) ->
                    "$prompt ${Tokenizer.ASSISTANT_TOKEN}"
                else ->
                    "${Tokenizer.USER_TOKEN}$prompt${Tokenizer.ASSISTANT_TOKEN}"
            }

            return if (reasoningMode && !assistantPrompt.endsWith(Tokenizer.THINK_START)) {
                "$assistantPrompt${Tokenizer.THINK_START}"
            } else {
                assistantPrompt
            }
        }

        /**
         * Preserve the active ARG5 model's tensor dimensions when reopening the app.
         * Fresh installations use a deterministic RAM/heap tier instead.
         */
        fun resolveConfig(
            context: Context,
            totalRamGb: Int,
            maxHeapMb: Long,
            availableRamGb: Float = totalRamGb.toFloat(),
            cpuCores: Int = Runtime.getRuntime().availableProcessors().coerceAtLeast(1),
            vulkanSupported: Boolean = true
        ): EngineConfig {
            val checkpoint = File(context.filesDir, "argus_model_weights.bin")
            val savedConfig = runCatching {
                if (!checkpoint.isFile) return@runCatching null
                val prefix = readCheckpointPrefix(checkpoint)
                if (
                    prefix[0] == MAGIC_0 && prefix[1] == MAGIC_1 &&
                    prefix[2] == MAGIC_2 &&
                    (prefix[3] == MAGIC_5 || prefix[3] == MAGIC_6)
                ) {
                    readCheckpointConfig(checkpoint)
                } else {
                    null
                }
            }.getOrNull()

            val deviceConfig = runCatching {
                EngineConfig.forDevice(
                    totalRamGb = totalRamGb,
                    maxHeapMb = maxHeapMb,
                    availableRamGb = availableRamGb,
                    cpuCores = cpuCores,
                    vulkanSupported = vulkanSupported
                )
            }.getOrNull()

            // Token IDs are part of the checkpoint contract. Preserve the saved
            // tokenizer algorithm and architecture for the active ARG5 model.
            // Fresh installations use the canonical BYTE_LEVEL_BPE_V1 tokenizer.
            val compatibleSavedConfig = savedConfig
            val resolvedConfig = compatibleSavedConfig ?: requireNotNull(deviceConfig) {
                "This device cannot currently allocate the minimum executable Argus model safely."
            }
            val savedParameterCount = compatibleSavedConfig?.let { saved ->
                ArgusArchitectureParameterEstimator.estimate(
                    ArgusArchitectureConfig(
                        layerCount = saved.layerCount,
                        hiddenSize = saved.dModel,
                        attentionHeadCount = saved.nHeads,
                        feedForwardSize = saved.dFf,
                        vocabularySize = saved.initialVocabularyCapacity,
                        contextLength = saved.maxSeqLen,
                        adapterRank = saved.loraRank,
                        positionEncodingKind = saved.positionEncoding
                    )
                ).totalTrainableParameters
            }
            val currentDeviceParameterCapacity = deviceConfig?.let { selected ->
                ArgusArchitectureParameterEstimator.estimate(
                    ArgusArchitectureConfig(
                        layerCount = selected.layerCount,
                        hiddenSize = selected.dModel,
                        attentionHeadCount = selected.nHeads,
                        feedForwardSize = selected.dFf,
                        vocabularySize = selected.initialVocabularyCapacity,
                        contextLength = selected.maxSeqLen,
                        adapterRank = selected.loraRank,
                        positionEncodingKind = selected.positionEncoding
                    )
                ).totalTrainableParameters
            }
            val accumulatedTrainingIsSafe = deviceConfig != null &&
                (compatibleSavedConfig == null ||
                    (
                        savedParameterCount != null &&
                            currentDeviceParameterCapacity != null &&
                            savedParameterCount <= currentDeviceParameterCapacity &&
                            runCatching {
                                compatibleSavedConfig.copy(gradientAccumulationEnabled = true)
                            }.isSuccess
                    ))
            val selectedTier = deviceConfig?.modelTier ?: resolvedConfig.modelTier
            val selectedBatchSize = if (accumulatedTrainingIsSafe) {
                deviceConfig.trainingBatchSize
            } else {
                1
            }
            return resolvedConfig.copy(
                modelTier = selectedTier,
                trainingBatchSize = selectedBatchSize,
                gradientAccumulationEnabled = accumulatedTrainingIsSafe
            )
        }

        private fun readCheckpointPrefix(file: File): ByteArray {
            require(file.length() >= 4L) { "Checkpoint header is incomplete." }
            FileInputStream(file).use { input ->
                val prefix = ByteArray(4)
                var offset = 0
                while (offset < prefix.size) {
                    val count = input.read(prefix, offset, prefix.size - offset)
                    if (count < 0) throw IllegalStateException("Checkpoint header is incomplete.")
                    offset += count
                }
                return prefix
            }
        }

        private fun readCheckpointConfig(file: File): EngineConfig {
            require(file.length() >= ARG5_HEADER_SIZE.toLong()) {
                "Checkpoint header is incomplete."
            }
            val headerBytes = readFilePrefix(file, ARG5_HEADER_SIZE)
            val header = ByteBuffer.wrap(headerBytes).order(ByteOrder.LITTLE_ENDIAN)
            require(
                header.get() == MAGIC_0 && header.get() == MAGIC_1 &&
                    header.get() == MAGIC_2
            ) { "Checkpoint magic is invalid." }
            val magicVersion = header.get()
            val isArg6 = magicVersion == MAGIC_6
            require(isArg6 || magicVersion == MAGIC_5) {
                "Checkpoint format is unsupported."
            }
            val expectedCheckpointVersion = if (isArg6) {
                ARG6_CHECKPOINT_VERSION
            } else {
                ARG5_CHECKPOINT_VERSION
            }
            require(header.int == expectedCheckpointVersion) {
                "Checkpoint format version is unsupported."
            }
            require(header.int == ARG5_HEADER_SIZE) {
                "Checkpoint fixed header size is invalid."
            }

            val architectureSchemaVersion = header.int
            val architectureIdLength = header.int
            val layerCount = header.int
            val savedDModel = header.int
            val savedNHeads = header.int
            val savedDFf = header.int
            val savedMaxSeq = header.int
            val savedLoraRank = header.int
            val savedVocabSize = header.int
            val savedVocabCap = header.int
            header.int // optimizer step
            val tokenizerSchemaVersion = header.int
            val tokenizerAlgorithmId = header.int
            val tokenizerMaxVocab = header.int
            val tokenizerMaxTokenLength = header.int
            val vocabularyEntryCount = header.int
            val tensorCount = header.int
            val payloadBytes = header.long
            header.int // payload checksum
            val flags = header.int

            require(architectureSchemaVersion == ArgusArchitectureConfig.CURRENT_SCHEMA_VERSION) {
                "Unsupported Argus architecture schema."
            }
            require(architectureIdLength in 1..512) {
                "Checkpoint architecture ID length is invalid."
            }
            require(layerCount in 1..32) {
                "Checkpoint layer count is invalid: $layerCount."
            }
            require(savedVocabSize > 0) {
                "Checkpoint vocabulary size is invalid."
            }
            require(savedVocabCap >= savedVocabSize) {
                "Checkpoint vocabulary capacity is invalid."
            }
            require(vocabularyEntryCount in 1..tokenizerMaxVocab) {
                "Checkpoint vocabulary entry count is invalid."
            }
            require(tensorCount in 1..2048) {
                "Checkpoint tensor count is invalid: $tensorCount."
            }
            var minimumPayloadBytes = Math.addExact(
                architectureIdLength.toLong(),
                TOKENIZER_FINGERPRINT_BYTES.toLong()
            )
            if (isArg6) {
                minimumPayloadBytes = Math.addExact(
                    minimumPayloadBytes,
                    TOKENIZER_FINGERPRINT_BYTES.toLong()
                )
            }
            require(payloadBytes >= minimumPayloadBytes) {
                "Checkpoint payload is too short for its identity manifest."
            }
            require(savedVocabSize == vocabularyEntryCount) {
                "Checkpoint vocabulary size does not match its entry count."
            }
            val expectedFlags = if (isArg6) ARG6_OPTIMIZER_FINGERPRINT_FLAG else 0
            require(flags == expectedFlags) {
                "Checkpoint uses unsupported format flags."
            }

            val tokenizerConfig = TokenizerConfig(
                schemaVersion = tokenizerSchemaVersion,
                algorithm = ArgusTokenizerAlgorithm.fromCheckpointId(tokenizerAlgorithmId),
                maxVocabularySize = tokenizerMaxVocab,
                maxTokenLength = tokenizerMaxTokenLength
            )
            return EngineConfig(
                dModel = savedDModel,
                nHeads = savedNHeads,
                dFf = savedDFf,
                maxSeqLen = savedMaxSeq,
                loraRank = savedLoraRank,
                layerCount = layerCount,
                isFullTrainingEnabled = true,
                tokenizerConfig = tokenizerConfig,
                initialVocabularyCapacity = savedVocabCap,
                gradientAccumulationEnabled = false
            )
        }

        private fun readFilePrefix(file: File, size: Int): ByteArray {
            FileInputStream(file).use { input ->
                val bytes = ByteArray(size)
                var offset = 0
                while (offset < bytes.size) {
                    val count = input.read(bytes, offset, bytes.size - offset)
                    if (count < 0) throw IllegalStateException("Checkpoint header is incomplete.")
                    offset += count
                }
                return bytes
            }
        }
        @JvmStatic
        fun createBlocking(context: Context, config: EngineConfig = EngineConfig()): ArgusNeuralEngine =
            createBlockingWithBackend(context, config, VulkanTrainingBackend)

        /** Internal injection seam for lifecycle tests and future backend implementations. */
        internal fun createBlockingWithBackend(
            context: Context,
            config: EngineConfig,
            computeBackend: ComputeBackend
        ): ArgusNeuralEngine = ArgusNeuralEngine(
            context.applicationContext,
            config,
            computeBackend
        ).also { engine ->
            engine.loadCheckpointIfExists()
        }

        suspend fun create(context: Context, config: EngineConfig = EngineConfig()): ArgusNeuralEngine =
            withContext(Dispatchers.IO) {
                createBlocking(context, config)
            }
    }

    init {
        initializeWeights()
    }

    // =====================================================================
    // Weight Initialization (Xavier / He Normal)
    // =====================================================================
    private fun initializeWeights() {
        val stdEmbed = 1.0f / sqrt(dModel.toFloat())
        for (i in wEmbed.indices) wEmbed[i] = (Random.nextFloat() * 2f - 1f) * stdEmbed

        val stdAttn = 1.0f / sqrt(dModel.toFloat())
        val stdLora = 1.0f / sqrt(loraRank.toFloat())
        val stdMlp = 1.0f / sqrt(dModel.toFloat())
        finalNormScale.fill(1f)

        for (b in blocks) {
            b.attentionNormScale.fill(1f)
            b.feedForwardNormScale.fill(1f)
            initFlatMatrix(b.wQ, dModel, dModel, stdAttn)
            initFlatMatrix(b.wK, dModel, dModel, stdAttn)
            initFlatMatrix(b.wV, dModel, dModel, stdAttn)
            initFlatMatrix(b.wO, dModel, dModel, stdAttn)

            initFlatMatrix(b.loraQa, dModel, loraRank, stdLora)
            b.loraQb.fill(0f)
            initFlatMatrix(b.loraVa, dModel, loraRank, stdLora)
            b.loraVb.fill(0f)

            initFlatMatrix(b.wGate, dModel, dFf, stdMlp)
            initFlatMatrix(b.wUp, dModel, dFf, stdMlp)
            initFlatMatrix(b.wDown, dFf, dModel, 1.0f / sqrt(dFf.toFloat()))
        }

        val stdHead = 1.0f / sqrt(dModel.toFloat())
        for (i in wHead.indices) wHead[i] = (Random.nextFloat() * 2f - 1f) * stdHead
    }

    private fun initFlatMatrix(mat: Float16ParameterArray, inDim: Int, outDim: Int, std: Float) {
        val size = inDim * outDim
        for (i in 0 until size) {
            mat[i] = (Random.nextFloat() * 2f - 1f) * std
        }
    }

    /**
     * Architecture metadata exposed by the active engine.
     */
    val architectureConfig: ArgusArchitectureConfig
        get() = config.toArgusArchitectureConfig(
            vocabularySize = vocabCap,
            layerCount = layerCount
        )

    val parameterBreakdown: ArgusParameterBreakdown
        get() = ArgusArchitectureParameterEstimator.estimate(architectureConfig)

    /**
     * Resident-tensor element count. The rotary architecture keeps no
     * position table, so this equals the trainable count; the estimator still
     * reports a separate fixed position buffer for the retired sinusoidal
     * architecture. Use countTrainableParameters() when a strict
     * trainable-weight count is required.
     */
    fun countTotalParameters(): Long =
        parameterBreakdown.totalResidentModelElements

    fun countTrainableParameters(): Long =
        parameterBreakdown.totalTrainableParameters

    fun calculateAdapterSizeBytes(): Long =
        ((dModel.toLong() * loraRank + loraRank.toLong() * dModel) * 2L) *
            Short.SIZE_BYTES.toLong() * layerCount.toLong()

    // =====================================================================
    // Vocab Capacity Management
    // =====================================================================
    private fun ensureVocabCapacity(requiredSize: Int) {
        if (requiredSize <= vocabCap) return
        val newCap = max(requiredSize + 64, vocabCap * 2)
        resizeVocabCapacityTo(newCap)
    }

    /**
     * Learns tokenizer merges from a document sample before its first neural update.
     * Existing token IDs and all existing tensor rows are retained when the vocabulary grows.
     */
    fun trainTokenizerFromCorpus(
        corpus: List<String>,
        onProgress: (TokenizerTrainingProgress) -> Unit = {}
    ): TokenizerTrainingResult {
        val result = synchronized(modelLock) {
            val previousVocabularySize = tokenizer.vocabSize
            val usesLearnedBpe = config.tokenizerConfig.algorithm.usesBpeMerges
            val previousMergeCount = if (usesLearnedBpe) tokenizer.mergeCount else 0
            // BPE merge rules are bounded by the serialized tokenizer format, not
            // by dModel or a per-call 64/96 rule constant. A merged byte sequence
            // can already exist in the vocabulary, so count remaining merge slots
            // separately from missing vocabulary entries.
            val mergeBudget = (
                config.tokenizerConfig.maxVocabularySize -
                    TokenizerConfig.MINIMUM_VOCAB_SIZE - previousMergeCount
            ).coerceAtLeast(0)
            val updatedVocabularySize = if (mergeBudget == 0) {
                previousVocabularySize
            } else {
                tokenizer.trainBpe(
                    corpus = corpus,
                    maxNewMerges = mergeBudget,
                    onProgress = onProgress
                )
            }
            ensureVocabCapacity(updatedVocabularySize)
            TokenizerTrainingResult(
                previousVocabularySize = previousVocabularySize,
                vocabularySize = tokenizer.vocabSize,
                tokensAdded = (tokenizer.vocabSize - previousVocabularySize).coerceAtLeast(0),
                previousMergeCount = previousMergeCount,
                mergeCount = if (usesLearnedBpe) tokenizer.mergeCount else 0
            )
        }

        if (result.tokensAdded > 0 || result.mergeCount > result.previousMergeCount) {
            if (!saveCheckpoint()) {
                ArgusDiagnosticBridge.warning(TAG, "Tokenizer vocabulary changed but the updated checkpoint could not be saved.")
            }
        }
        return result
    }

    private fun resizeVocabCapacityTo(
        targetCap: Int,
        restoringCheckpoint: Boolean = false
    ) {
        if (targetCap <= 0 || targetCap == vocabCap) return
        if (!restoringCheckpoint) {
            check(computeBackend.synchronizeAuthoritativeState()) {
                "Model weights and optimizer moments must be recovered before vocabulary capacity changes."
            }
        }
        requireSafeVocabularyCapacity(targetCap)
        val targetElements = Math.multiplyExact(targetCap, dModel)
        val newEmbed = Float16ParameterArray(targetElements)
        val newHead = Float16ParameterArray(targetElements)
        val newMEmbed = FloatArray(targetElements)
        val newVEmbed = FloatArray(targetElements)
        val newMHead = FloatArray(targetElements)
        val newVHead = FloatArray(targetElements)

        newEmbed.copyFrom(wEmbed, 0, 0, min(wEmbed.size, newEmbed.size))
        newHead.copyFrom(wHead, 0, 0, min(wHead.size, newHead.size))
        System.arraycopy(mEmbed, 0, newMEmbed, 0, min(mEmbed.size, newMEmbed.size))
        System.arraycopy(vEmbed, 0, newVEmbed, 0, min(vEmbed.size, newVEmbed.size))
        System.arraycopy(mHead, 0, newMHead, 0, min(mHead.size, newMHead.size))
        System.arraycopy(vHead, 0, newVHead, 0, min(vHead.size, newVHead.size))

        if (targetCap > vocabCap) {
            val stdEmbed = 1.0f / sqrt(dModel.toFloat())
            for (i in (vocabCap * dModel) until targetElements) {
                newEmbed[i] = (Random.nextFloat() * 2f - 1f) * stdEmbed
                newHead[i] = (Random.nextFloat() * 2f - 1f) * stdEmbed
            }
        }

        wEmbed = newEmbed
        wHead = newHead
        mEmbed = newMEmbed
        vEmbed = newVEmbed
        mHead = newMHead
        vHead = newVHead
        vocabCap = targetCap
        if (!restoringCheckpoint) {
            synchronizeVulkanModelTensorResidency("vocabulary-capacity replacement")
        }
    }

    // =====================================================================
    // Generation (Deterministic inference with frozen vocabulary)
    // =====================================================================
    suspend fun generate(
        prompt: String,
        maxNewTokens: Int = 60,
        temperature: Float = 0.7f,
        includeReasoningMarkers: Boolean = false,
        reasoningMode: Boolean = false
    ): String = generatePolicyRollout(
        prompt = prompt,
        maxNewTokens = maxNewTokens,
        temperature = temperature,
        includeReasoningMarkers = includeReasoningMarkers,
        reasoningMode = reasoningMode
    ).text

    internal suspend fun generatePolicyRollout(
        prompt: String,
        maxNewTokens: Int = 60,
        temperature: Float = 0.7f,
        includeReasoningMarkers: Boolean = false,
        reasoningMode: Boolean = false,
        maxContextTokens: Int = maxSeqLen
    ): GeneratedPolicyRollout = withContext(Dispatchers.Default) {
        val generationContext = currentCoroutineContext()
        generationContext.ensureActive()
        synchronized(modelLock) {
            generationContext.ensureActive()
            check(VulkanTrainingBackend.synchronizeModelParameterMirrors()) {
                "GPU-resident model weights could not be recovered before CPU autoregressive inference."
            }
            val formattedPrompt = formatGenerationPrompt(prompt, reasoningMode)

            // PENTING: autoRegister = false saat inference agar kamus token stabil
            val rawTokens = tokenizer.encodeToIds(formattedPrompt, autoRegister = false)
            generationContext.ensureActive()
            if (rawTokens.isEmpty()) {
                return@withContext GeneratedPolicyRollout(
                    text = "Input kosong.",
                    promptTokenIds = IntArray(0),
                    completionTokenIds = IntArray(0),
                    behaviorLogProbabilities = FloatArray(0)
                )
            }

            val currentVocab = tokenizer.vocabSize
            val effectiveContextLength = maxContextTokens.coerceIn(2, maxSeqLen)
            val generationWindow = resolveGenerationTokenWindow(effectiveContextLength, maxNewTokens)
            val maxPromptLen = generationWindow.promptTokenLimit
            val effective = if (rawTokens.size > maxPromptLen) rawTokens.copyOfRange(rawTokens.size - maxPromptLen, rawTokens.size)
            else rawTokens
            val currentTokens = effective.toMutableList()
            val generatedTokens = mutableListOf<Int>()
            val generatedLogProbabilities = mutableListOf<Float>()

            val kCache = Array(layerCount) { FloatArray(maxSeqLen * dModel) }
            val vCache = Array(layerCount) { FloatArray(maxSeqLen * dModel) }

            val initialLen = currentTokens.size
            val hidden = FloatArray(dModel)
            val q = FloatArray(dModel)
            val k = FloatArray(dModel)
            val v = FloatArray(dModel)
            val loraMid = FloatArray(loraRank)
            val attnOut = FloatArray(dModel)
            val projBuf = FloatArray(dModel)
            val h1 = FloatArray(dModel)
            val gate = FloatArray(dFf)
            val up = FloatArray(dFf)
            val act = FloatArray(dFf)
            val down = FloatArray(dModel)
            val h2 = FloatArray(dModel)
            val normalizedHidden = FloatArray(dModel)
            val normalizedH1 = FloatArray(dModel)
            val logits = FloatArray(currentVocab)

            val embedScale = sqrt(dModel.toFloat())

            // Prefill: K,V untuk semua posisi prompt dan aktivasi multi-layer
            for (pos in 0 until initialLen) {
                generationContext.ensureActive()
                computeTokenEmbedding(currentTokens[pos], embedScale, hidden)
                for (layer in 0 until layerCount) {
                    generationContext.ensureActive()
                    val b = blocks[layer]
                    ArgusRmsNorm.normalize(hidden, b.attentionNormScale, normalizedHidden)
                    computeLinear(normalizedHidden, b.wK, dModel, dModel, k)
                    // Keys enter the cache already rotated for their position;
                    // queries are rotated for the current position, matching
                    // the training forward pass exactly.
                    RotaryPositionEncoding.rotateRowInPlace(k, nHeads, headDim, pos)
                    System.arraycopy(k, 0, kCache[layer], pos * dModel, dModel)
                    computeLinearWithLora(normalizedHidden, b.wV, b.loraVa, b.loraVb, dModel, dModel, loraRank, loraMid, v)
                    System.arraycopy(v, 0, vCache[layer], pos * dModel, dModel)

                    computeLinearWithLora(normalizedHidden, b.wQ, b.loraQa, b.loraQb, dModel, dModel, loraRank, loraMid, q)
                    RotaryPositionEncoding.rotateRowInPlace(q, nHeads, headDim, pos)

                    attnOut.fill(0f)
                    val seqSoFar = pos + 1
                    val scores = FloatArray(seqSoFar)

                    for (h in 0 until nHeads) {
                        generationContext.ensureActive()
                        val hOffset = h * headDim
                        var maxScore = -Float.MAX_VALUE
                        for (j in 0 until seqSoFar) {
                            if ((j and 0x3F) == 0) generationContext.ensureActive()
                            var dot = 0f
                            val kOffset = j * dModel + hOffset
                            for (d in 0 until headDim) dot += q[hOffset + d] * kCache[layer][kOffset + d]
                            val sc = dot * scale
                            scores[j] = sc
                            if (sc > maxScore) maxScore = sc
                        }
                        var sumExp = 0f
                        for (j in 0 until seqSoFar) {
                            val e = exp(scores[j] - maxScore)
                            scores[j] = e; sumExp += e
                        }
                        val invSum = 1.0f / max(sumExp, 1e-9f)
                        for (j in 0 until seqSoFar) scores[j] *= invSum

                        for (d in 0 until headDim) {
                            var weightedV = 0f
                            for (j in 0 until seqSoFar) {
                                if ((j and 0x3F) == 0) generationContext.ensureActive()
                                val vOffset = j * dModel + hOffset
                                weightedV += scores[j] * vCache[layer][vOffset + d]
                            }
                            attnOut[hOffset + d] = weightedV
                        }
                    }

                    computeLinear(attnOut, b.wO, dModel, dModel, projBuf)
                    for (d in 0 until dModel) h1[d] = hidden[d] + projBuf[d]
                    ArgusRmsNorm.normalize(h1, b.feedForwardNormScale, normalizedH1)

                    computeLinear(normalizedH1, b.wGate, dModel, dFf, gate)
                    computeLinear(normalizedH1, b.wUp, dModel, dFf, up)
                    for (d in 0 until dFf) {
                        val sig = 1.0f / (1.0f + exp(-gate[d]))
                        act[d] = (gate[d] * sig) * up[d]
                    }
                    computeLinear(act, b.wDown, dFf, dModel, down)
                    for (d in 0 until dModel) h2[d] = h1[d] + down[d]
                    System.arraycopy(h2, 0, hidden, 0, dModel)
                }
            }

            // Decode loop
            var currentPos = initialLen - 1
            for (step in 0 until generationWindow.outputTokenLimit) {
                generationContext.ensureActive()
                if (currentPos >= maxSeqLen - 1) break

                val lastTok = currentTokens[currentPos]
                computeTokenEmbedding(lastTok, embedScale, hidden)

                for (layer in 0 until layerCount) {
                    generationContext.ensureActive()
                    val b = blocks[layer]
                    ArgusRmsNorm.normalize(hidden, b.attentionNormScale, normalizedHidden)
                    if (step > 0) {
                        computeLinear(normalizedHidden, b.wK, dModel, dModel, k)
                        RotaryPositionEncoding.rotateRowInPlace(k, nHeads, headDim, currentPos)
                        System.arraycopy(k, 0, kCache[layer], currentPos * dModel, dModel)
                        computeLinearWithLora(normalizedHidden, b.wV, b.loraVa, b.loraVb, dModel, dModel, loraRank, loraMid, v)
                        System.arraycopy(v, 0, vCache[layer], currentPos * dModel, dModel)
                    }

                    computeLinearWithLora(normalizedHidden, b.wQ, b.loraQa, b.loraQb, dModel, dModel, loraRank, loraMid, q)
                    RotaryPositionEncoding.rotateRowInPlace(q, nHeads, headDim, currentPos)

                    attnOut.fill(0f)
                    val seqSoFar = currentPos + 1
                    val scores = FloatArray(seqSoFar)

                    for (h in 0 until nHeads) {
                        generationContext.ensureActive()
                        val hOffset = h * headDim
                        var maxScore = -Float.MAX_VALUE
                        for (j in 0 until seqSoFar) {
                            if ((j and 0x3F) == 0) generationContext.ensureActive()
                            var dot = 0f
                            val kOffset = j * dModel + hOffset
                            for (d in 0 until headDim) dot += q[hOffset + d] * kCache[layer][kOffset + d]
                            val sc = dot * scale
                            scores[j] = sc
                            if (sc > maxScore) maxScore = sc
                        }
                        var sumExp = 0f
                        for (j in 0 until seqSoFar) {
                            val e = exp(scores[j] - maxScore)
                            scores[j] = e; sumExp += e
                        }
                        val invSum = 1.0f / max(sumExp, 1e-9f)
                        for (j in 0 until seqSoFar) scores[j] *= invSum

                        for (d in 0 until headDim) {
                            var weightedV = 0f
                            for (j in 0 until seqSoFar) {
                                if ((j and 0x3F) == 0) generationContext.ensureActive()
                                val vOffset = j * dModel + hOffset
                                weightedV += scores[j] * vCache[layer][vOffset + d]
                            }
                            attnOut[hOffset + d] = weightedV
                        }
                    }

                    computeLinear(attnOut, b.wO, dModel, dModel, projBuf)
                    for (d in 0 until dModel) h1[d] = hidden[d] + projBuf[d]
                    ArgusRmsNorm.normalize(h1, b.feedForwardNormScale, normalizedH1)

                    computeLinear(normalizedH1, b.wGate, dModel, dFf, gate)
                    computeLinear(normalizedH1, b.wUp, dModel, dFf, up)
                    for (d in 0 until dFf) {
                        val sig = 1.0f / (1.0f + exp(-gate[d]))
                        act[d] = (gate[d] * sig) * up[d]
                    }
                    computeLinear(act, b.wDown, dFf, dModel, down)
                    for (d in 0 until dModel) h2[d] = h1[d] + down[d]
                    System.arraycopy(h2, 0, hidden, 0, dModel)
                }

                ArgusRmsNorm.normalize(hidden, finalNormScale, normalizedHidden)
                for (vIdx in 0 until currentVocab) {
                    if ((vIdx and 0x3F) == 0) generationContext.ensureActive()
                    var sum = 0f
                    val wOff = vIdx * dModel
                    for (d in 0 until dModel) sum += normalizedHidden[d] * wHead[wOff + d]
                    logits[vIdx] = sum
                }

                val sampledToken = sampleLogitsWithLogProbability(
                    logits = logits,
                    vocabSize = currentVocab,
                    temperature = temperature
                )
                val nextToken = sampledToken.tokenId
                if (nextToken == Tokenizer.EOS_ID) break

                generatedTokens.add(nextToken)
                generatedLogProbabilities.add(sampledToken.logProbability)
                currentTokens.add(nextToken)
                currentPos++
            }

            generationContext.ensureActive()
            val decoded = tokenizer.decode(
                generatedTokens,
                keepReasoningTokens = includeReasoningMarkers || reasoningMode
            )
            GeneratedPolicyRollout(
                text = if (decoded.isBlank()) "..." else decoded,
                promptTokenIds = effective.copyOf(),
                completionTokenIds = generatedTokens.toIntArray(),
                behaviorLogProbabilities = generatedLogProbabilities.toFloatArray()
            )
        }
    }

    /**
     * Generates a response beginning at the trained THINK prefix. The returned text
     * retains <THINK> and </THINK> so callers can distinguish the reasoning trace
     * from the final assistant answer.
     */
    suspend fun generateReasoning(
        prompt: String,
        maxNewTokens: Int = 120,
        temperature: Float = 0.7f
    ): String = generate(
        prompt = prompt,
        maxNewTokens = maxNewTokens,
        temperature = temperature,
        includeReasoningMarkers = true,
        reasoningMode = true
    )

    // =====================================================================
    // Training: Full-Parameter Backprop with Per-Window Gradient Accumulation
    // =====================================================================
    /**
     * Computes next-token cross-entropy without changing weights, optimizer state,
     * tokenizer vocabulary, or checkpoint files. Use only on held-out validation text.
     */
    fun evaluateLoss(text: String): Float = evaluateLossWithTargetCount(text).meanLoss

    /**
     * Computes held-out next-token cross-entropy and the exact number of scored targets.
     * No parameters, optimizer state, tokenizer vocabulary, or checkpoint files are changed.
     */
    fun evaluateLossWithTargetCount(text: String): LossEvaluation = synchronized(modelLock) {
        val tokens = tokenizer.encodeToIds(text, autoRegister = false)
        if (tokens.size < 2 || tokenizer.vocabSize > vocabCap) {
            return@synchronized LossEvaluation(Float.NaN, 0, 0)
        }

        val currentVocab = tokenizer.vocabSize
        if (tokens.size <= maxSeqLen) {
            val loss = trainSingleWindow(
                tokens,
                currentVocab,
                updateParameters = false
            )
            return@synchronized LossEvaluation(
                meanLoss = loss,
                targetCount = if (loss.isFinite()) tokens.size - 1 else 0,
                evaluatedDocumentCount = if (loss.isFinite()) 1 else 0,
                scoredUtf8ByteCount = if (loss.isFinite()) {
                    tokenizer.utf8ByteCountForTokenIds(tokens, startIndex = 1)
                } else {
                    0L
                }
            )
        }

        val overlapTokens = min(24, maxSeqLen - 1)
        val stride = (maxSeqLen - overlapTokens).coerceAtLeast(1)
        var weightedLoss = 0f
        var evaluatedTargets = 0
        var scoredUtf8ByteCount = 0L
        var start = 0

        while (start < tokens.size - 1) {
            val end = min(start + maxSeqLen, tokens.size)
            val windowTokens = tokens.copyOfRange(start, end)
            if (windowTokens.size >= 2) {
                val firstTargetIndex = if (start == 0 || overlapTokens == 0) 0 else overlapTokens - 1
                val targetCount = (windowTokens.size - 1 - firstTargetIndex).coerceAtLeast(0)
                if (targetCount > 0) {
                    val windowLoss = trainSingleWindow(
                        seq = windowTokens,
                        currentVocab = currentVocab,
                        updateParameters = false,
                        firstTargetIndex = firstTargetIndex
                    )
                    if (windowLoss.isFinite()) {
                        weightedLoss += windowLoss * targetCount
                        evaluatedTargets += targetCount
                        scoredUtf8ByteCount = Math.addExact(
                            scoredUtf8ByteCount,
                            tokenizer.utf8ByteCountForTokenIds(
                                windowTokens,
                                startIndex = firstTargetIndex + 1
                            )
                        )
                    }
                }
            }
            if (end >= tokens.size) break
            start += stride
        }

        val meanLoss = if (evaluatedTargets > 0) {
            weightedLoss / evaluatedTargets
        } else {
            Float.NaN
        }
        LossEvaluation(
            meanLoss = meanLoss,
            targetCount = evaluatedTargets,
            evaluatedDocumentCount = if (evaluatedTargets > 0) 1 else 0,
            scoredUtf8ByteCount = scoredUtf8ByteCount
        )
    }

    /**
     * Aggregates document losses by scored next-token targets, not by document count.
     * The model lock prevents training from changing weights between validation documents.
     */
    fun evaluateCorpusLoss(texts: List<String>): LossEvaluation = synchronized(modelLock) {
        var weightedLoss = 0.0
        var targetCount = 0
        var evaluatedDocumentCount = 0
        var scoredUtf8ByteCount = 0L
        texts.forEach { text ->
            val result = evaluateLossWithTargetCount(text)
            if (result.targetCount > 0 && result.meanLoss.isFinite()) {
                weightedLoss += result.meanLoss.toDouble() * result.targetCount
                targetCount += result.targetCount
                evaluatedDocumentCount += result.evaluatedDocumentCount
                scoredUtf8ByteCount = TokenizerEvaluationMetrics.addScoredDocumentBytes(
                    scoredUtf8ByteCount,
                    result
                )
            }
        }
        val meanLoss = if (targetCount > 0) {
            (weightedLoss / targetCount).toFloat()
        } else {
            Float.NaN
        }
        LossEvaluation(meanLoss, targetCount, evaluatedDocumentCount, scoredUtf8ByteCount)
    }

    /**
     * Returns exp(crossEntropy). Use the same fixed held-out corpus between evaluations.
     */
    fun evaluatePerplexity(text: String): Float {
        val loss = evaluateLoss(text)
        return if (loss.isFinite()) exp(loss) else Float.NaN
    }

    /**
     * Returns held-out negative log-likelihood in bits per original UTF-8 byte.
     * Unlike loss per token, this metric remains comparable when token boundaries
     * or vocabulary sizes differ between model/tokenizer revisions.
     */
    fun evaluateBitsPerByte(text: String): Float {
        val evaluation = evaluateLossWithTargetCount(text)
        if (evaluation.targetCount <= 0 || !evaluation.meanLoss.isFinite()) {
            return Float.NaN
        }
        val totalNegativeLogLikelihood =
            evaluation.meanLoss.toDouble() * evaluation.targetCount.toDouble()
        return TokenizerEvaluationMetrics.bitsPerByte(
            totalNegativeLogLikelihood = totalNegativeLogLikelihood,
            utf8ByteCount = tokenizer.utf8ByteCount(text)
        )
    }

    /** Aggregates held-out likelihood across documents before byte normalization. */
    fun evaluateCorpusBitsPerByte(texts: List<String>): Float {
        val evaluation = evaluateCorpusLoss(texts)
        if (evaluation.targetCount <= 0 || !evaluation.meanLoss.isFinite()) {
            return Float.NaN
        }
        val totalNegativeLogLikelihood =
            evaluation.meanLoss.toDouble() * evaluation.targetCount.toDouble()
        return TokenizerEvaluationMetrics.bitsPerByte(
            totalNegativeLogLikelihood = totalNegativeLogLikelihood,
            utf8ByteCount = evaluation.scoredUtf8ByteCount
        )
    }

    /**
     * Compares one analytic backprop gradient with a central finite-difference estimate.
     * This diagnostic is internal to the module, only supports short single-window inputs,
     * and never applies Adam, changes the tokenizer, or writes a checkpoint. Pass -1 as the
     * parameter index to inspect the coordinate with the largest absolute analytic gradient.
     */
    internal fun checkGradient(
        text: String,
        parameterName: String,
        parameterIndex: Int,
        epsilon: Float = 1e-2f
    ): GradientCheckResult = synchronized(modelLock) {
        require(epsilon.isFinite() && epsilon > 0f) {
            "Finite-difference epsilon must be finite and positive."
        }
        val tokens = tokenizer.encodeToIds(text, autoRegister = false)
        require(tokens.size in 2..maxSeqLen) {
            "Gradient checking requires 2..${maxSeqLen} encoded tokens; got ${tokens.size}."
        }

        val parameter = gradientParameterArray(parameterName)
        require(parameterIndex == -1 || parameterIndex in parameter.indices) {
            "Parameter index must be -1 (largest-magnitude gradient) or a valid index in ${parameterName}."
        }

        val probe = GradientProbe(parameterName, parameterIndex)
        val currentVocab = tokenizer.vocabSize
        val baseLoss = trainSingleWindow(
            seq = tokens,
            currentVocab = currentVocab,
            updateParameters = false,
            gradientProbe = probe
        )
        check(baseLoss.isFinite() && probe.analyticalGradient.isFinite()) {
            "Analytic gradient computation returned a non-finite value."
        }

        val resolvedIndex = probe.parameterIndex
        val originalValue = parameter[resolvedIndex]
        var plusLoss = Float.NaN
        var minusLoss = Float.NaN
        var plusParameterValue = originalValue
        var minusParameterValue = originalValue
        val probeEpsilon = max(epsilon, 0.05f)
        try {
            parameter[resolvedIndex] = originalValue + probeEpsilon
            plusParameterValue = parameter[resolvedIndex]
            plusLoss = trainSingleWindow(tokens, currentVocab, updateParameters = false)

            parameter[resolvedIndex] = originalValue - probeEpsilon
            minusParameterValue = parameter[resolvedIndex]
            minusLoss = trainSingleWindow(tokens, currentVocab, updateParameters = false)
        } finally {
            parameter[resolvedIndex] = originalValue
        }

        check(plusLoss.isFinite() && minusLoss.isFinite()) {
            "Finite-difference loss evaluation returned a non-finite value."
        }
        val representedDelta = plusParameterValue - minusParameterValue
        check(representedDelta != 0f) {
            "FP16 parameter quantization is too coarse for this finite-difference probe."
        }
        val numericalGradient = (plusLoss - minusLoss) / representedDelta
        val absoluteError = kotlin.math.abs(probe.analyticalGradient - numericalGradient)
        val magnitude = max(
            kotlin.math.abs(probe.analyticalGradient),
            kotlin.math.abs(numericalGradient)
        )
        val relativeError = if (magnitude > 1e-8f) {
            absoluteError / magnitude
        } else {
            absoluteError
        }

        GradientCheckResult(
            parameterName = parameterName,
            parameterIndex = resolvedIndex,
            meanLoss = baseLoss,
            analyticalGradient = probe.analyticalGradient,
            numericalGradient = numericalGradient,
            absoluteError = absoluteError,
            relativeError = relativeError
        )
    }

    private fun gradientParameterArray(parameterName: String): Float16ParameterArray {
        if (parameterName == "wHead") return wHead
        if (parameterName == "wEmbed") return wEmbed
        if (parameterName == "final_norm.scale") return finalNormScale

        val (targetLayer, simpleName) = if (parameterName.startsWith("layers.")) {
            val parts = parameterName.split(".", limit = 3)
            val layerIdx = parts[1].toIntOrNull()
                ?: throw IllegalArgumentException("Invalid layer index in parameter: $parameterName")
            require(layerIdx in 0 until layerCount) {
                "Layer index $layerIdx out of range for $layerCount layers."
            }
            layerIdx to parts[2]
        } else {
            0 to parameterName
        }

        val b = blocks[targetLayer]
        return when (simpleName) {
            "wDown", "feed_forward.down.weight" -> b.wDown
            "wUp", "feed_forward.up.weight" -> b.wUp
            "wGate", "feed_forward.gate.weight" -> b.wGate
            "wO", "attention.output.weight" -> b.wO
            "wQ", "attention.query.weight" -> b.wQ
            "wK", "attention.key.weight" -> b.wK
            "wV", "attention.value.weight" -> b.wV
            "normalization.attention.scale", "attentionNormScale" -> b.attentionNormScale
            "normalization.feed_forward.scale", "feedForwardNormScale" -> b.feedForwardNormScale
            "loraQa", "adapter.q.a" -> b.loraQa
            "loraQb", "adapter.q.b" -> b.loraQb
            "loraVa", "adapter.v.a" -> b.loraVa
            "loraVb", "adapter.v.b" -> b.loraVb
            else -> throw IllegalArgumentException("Unsupported gradient-check parameter: $parameterName")
        }
    }

    fun trainStep(text: String): Float = trainStepDetailed(text).loss

    fun trainStepDetailed(text: String): NeuralTrainingStepResult =
        trainBatchDetailed(listOf(text)).samples.single()

    /**
     * Performs a serial micro-batch of independent sequences with one shared AdamW update.
     * Activations are released between samples; only the accumulated parameter gradients
     * remain resident. The accepted batch size is strictly bounded to 1..8.
     */
    fun trainBatchDetailed(
        texts: List<String>,
        runtimeContextLength: Int = maxSeqLen,
        autoCheckpoint: Boolean = true
    ): NeuralTrainingBatchResult {
        require(runtimeContextLength in 2..maxSeqLen) {
            "Runtime context length must be between 2 and the configured model context."
        }
        require(texts.size in 1..8) {
            "Training batch size must be between 1 and 8."
        }
        if (!config.gradientAccumulationEnabled) {
            require(texts.size == 1) {
                "This low-memory training configuration requires a single sample per batch."
            }
            return trainSingleSampleSequential(
                text = texts.single(),
                runtimeContextLength = runtimeContextLength,
                autoCheckpoint = autoCheckpoint
            )
        }

        var shouldSaveCheckpoint = false
        val result = synchronized(modelLock) {
            val initialAdamStep = adamStep
            ensureVocabCapacity(tokenizer.vocabSize)
            val accumulator = createBatchGradientAccumulator()
            val sampleResults = ArrayList<NeuralTrainingStepResult>(texts.size)

            try {
                for (text in texts) {
                    val tokens = tokenizer.encodeToIds(text, autoRegister = false)
                    if (tokens.size < 2) {
                        sampleResults += NeuralTrainingStepResult(
                            loss = Float.NaN,
                            inputTokenCount = tokens.size,
                            predictionTargetCount = 0,
                            contextWindowCount = 0,
                            optimizerUpdateCount = 0,
                            vocabularySize = tokenizer.vocabSize
                        )
                        continue
                    }

                    ensureVocabCapacity(tokenizer.vocabSize)
                    val currentVocab = tokenizer.vocabSize
                    var contextWindowCount = 0
                    var predictionTargetCount = 0
                    var weightedLoss = 0f
                    var trainedTargets = 0

                    if (tokens.size <= runtimeContextLength) {
                        val windowLoss = trainSingleWindow(
                            seq = tokens,
                            currentVocab = currentVocab,
                            gradientAccumulator = accumulator
                        )
                        if (windowLoss.isFinite()) {
                            contextWindowCount = 1
                            predictionTargetCount = tokens.size - 1
                            trainedTargets = tokens.size - 1
                            weightedLoss = windowLoss * (tokens.size - 1)
                        }
                    } else {
                        val overlapTokens = min(24, runtimeContextLength - 1)
                        val stride = (runtimeContextLength - overlapTokens).coerceAtLeast(1)
                        var start = 0
                        while (start < tokens.size - 1) {
                            val end = min(start + runtimeContextLength, tokens.size)
                            val windowSequence = tokens.copyOfRange(start, end)
                            if (windowSequence.size >= 2) {
                                val firstTargetIndex =
                                    if (start == 0 || overlapTokens == 0) 0 else overlapTokens - 1
                                val targetCount =
                                    (windowSequence.size - 1 - firstTargetIndex).coerceAtLeast(0)
                                if (targetCount > 0) {
                                    val windowLoss = trainSingleWindow(
                                        seq = windowSequence,
                                        currentVocab = currentVocab,
                                        firstTargetIndex = firstTargetIndex,
                                        gradientAccumulator = accumulator
                                    )
                                    if (windowLoss.isFinite()) {
                                        contextWindowCount++
                                        weightedLoss += windowLoss * targetCount
                                        trainedTargets += targetCount
                                        predictionTargetCount += targetCount
                                    }
                                }
                            }
                            if (end >= tokens.size) break
                            start += stride
                        }
                    }

                    sampleResults += NeuralTrainingStepResult(
                        loss = if (trainedTargets > 0) {
                            weightedLoss / trainedTargets
                        } else {
                            Float.NaN
                        },
                        inputTokenCount = tokens.size,
                        predictionTargetCount = predictionTargetCount,
                        contextWindowCount = contextWindowCount,
                        optimizerUpdateCount = 0,
                        vocabularySize = currentVocab
                    )
                }

                val expectedOptimizerUpdates = if (accumulator.targetCount > 0) 1 else 0
                val firstTrainableSample = sampleResults.indexOfFirst { sample ->
                    sample.loss.isFinite() && sample.predictionTargetCount > 0
                }
                val reportedSamples = ArrayList<NeuralTrainingStepResult>(sampleResults.size)
                sampleResults.forEachIndexed { index, sample ->
                    reportedSamples.add(
                        sample.copy(
                            optimizerUpdateCount = if (index == firstTrainableSample) {
                                expectedOptimizerUpdates
                            } else {
                                0
                            }
                        )
                    )
                }

                // Allocate the full result before AdamW can commit. No result-list
                // allocation is permitted after model parameters or moments are updated.
                val completedBatch = NeuralTrainingBatchResult(
                    samples = reportedSamples,
                    optimizerUpdateCount = expectedOptimizerUpdates,
                    totalPredictionTargetCount = accumulator.targetCount
                )

                if (accumulator.targetCount > 0) {
                    applyAccumulatedGradients(accumulator)
                }

                val actualOptimizerUpdates = (adamStep - initialAdamStep).coerceAtLeast(0)
                check(actualOptimizerUpdates == expectedOptimizerUpdates) {
                    "The optimizer committed $actualOptimizerUpdates updates; expected $expectedOptimizerUpdates."
                }
                if (adamStep / CHECKPOINT_INTERVAL > initialAdamStep / CHECKPOINT_INTERVAL) {
                    shouldSaveCheckpoint = true
                }

                completedBatch
            } finally {
                // An exception before the optimizer commit must release the accumulated
                // resident buffer. After a committed update, the manager's PREPARED
                // journal/checkpoint recovery still decides whether to keep or roll back.
                val remainingResident = accumulator.resident
                if (remainingResident != null) {
                    VulkanTrainingBackend.discardResidentGradientAccumulator(remainingResident)
                    accumulator.resident = null
                }
            }
        }

        if (autoCheckpoint && shouldSaveCheckpoint) {
            runCatching { saveCheckpoint() }
                .onFailure { ArgusDiagnosticBridge.error(TAG, "Auto-checkpoint save failed", it) }
        }
        return result
    }

    /**
     * Low-memory training path for device configurations that cannot safely reserve
     * an additional gradient-accumulation tensor. It retains per-window Adam updates
     * and is deliberately restricted to a single sample per batch.
     */
    private fun trainSingleSampleSequential(
        text: String,
        runtimeContextLength: Int,
        autoCheckpoint: Boolean
    ): NeuralTrainingBatchResult {
        var shouldSaveCheckpoint = false
        val result = synchronized(modelLock) {
            val initialAdamStep = adamStep
            val tokens = tokenizer.encodeToIds(text, autoRegister = false)
            if (tokens.size < 2) {
                return@synchronized NeuralTrainingBatchResult(
                    samples = listOf(
                        NeuralTrainingStepResult(
                            loss = Float.NaN,
                            inputTokenCount = tokens.size,
                            predictionTargetCount = 0,
                            contextWindowCount = 0,
                            optimizerUpdateCount = 0,
                            vocabularySize = tokenizer.vocabSize
                        )
                    ),
                    optimizerUpdateCount = 0,
                    totalPredictionTargetCount = 0
                )
            }

            ensureVocabCapacity(tokenizer.vocabSize)
            val currentVocab = tokenizer.vocabSize
            var contextWindowCount = 0
            var predictionTargetCount = 0
            var weightedLoss = 0f
            var trainedTargets = 0

            if (tokens.size <= runtimeContextLength) {
                val loss = trainSingleWindow(tokens, currentVocab)
                if (loss.isFinite()) {
                    contextWindowCount = 1
                    predictionTargetCount = tokens.size - 1
                    trainedTargets = tokens.size - 1
                    weightedLoss = loss * (tokens.size - 1)
                }
            } else {
                val overlapTokens = min(24, runtimeContextLength - 1)
                val stride = (runtimeContextLength - overlapTokens).coerceAtLeast(1)
                var start = 0
                while (start < tokens.size - 1) {
                    val end = min(start + runtimeContextLength, tokens.size)
                    val windowSequence = tokens.copyOfRange(start, end)
                    if (windowSequence.size >= 2) {
                        val firstTargetIndex =
                            if (start == 0 || overlapTokens == 0) 0 else overlapTokens - 1
                        val targetCount =
                            (windowSequence.size - 1 - firstTargetIndex).coerceAtLeast(0)
                        if (targetCount > 0) {
                            val loss = trainSingleWindow(
                                seq = windowSequence,
                                currentVocab = currentVocab,
                                firstTargetIndex = firstTargetIndex
                            )
                            if (loss.isFinite()) {
                                contextWindowCount++
                                predictionTargetCount += targetCount
                                trainedTargets += targetCount
                                weightedLoss += loss * targetCount
                            }
                        }
                    }
                    if (end >= tokens.size) break
                    start += stride
                }
            }

            if (adamStep / CHECKPOINT_INTERVAL > initialAdamStep / CHECKPOINT_INTERVAL) {
                shouldSaveCheckpoint = true
            }
            val optimizerUpdates = (adamStep - initialAdamStep).coerceAtLeast(0)
            val stepResult = NeuralTrainingStepResult(
                loss = if (trainedTargets > 0) weightedLoss / trainedTargets else Float.NaN,
                inputTokenCount = tokens.size,
                predictionTargetCount = predictionTargetCount,
                contextWindowCount = contextWindowCount,
                optimizerUpdateCount = optimizerUpdates,
                vocabularySize = currentVocab
            )
            NeuralTrainingBatchResult(
                samples = listOf(stepResult),
                optimizerUpdateCount = optimizerUpdates,
                totalPredictionTargetCount = predictionTargetCount
            )
        }

        if (autoCheckpoint && shouldSaveCheckpoint) {
            runCatching { saveCheckpoint() }
                .onFailure { ArgusDiagnosticBridge.error(TAG, "Auto-checkpoint save failed", it) }
        }
        return result
    }

    internal fun trainGrpoGroup(
        samples: List<GrpoPolicyTrainingSample>,
        clipEpsilon: Float,
        klCoefficient: Float,
        temperature: Float,
        ppoEpochs: Int,
        runtimeSafetyCheck: () -> Unit = {}
    ): GrpoOptimizerResult {
        if (!isCheckpointStateVerified) {
            check(saveCheckpoint()) {
                "GRPO cannot start because its baseline checkpoint could not be verified."
            }
        }
        try {
        require(samples.size in 2..8)
        require(clipEpsilon.isFinite() && clipEpsilon in 0.01f..0.5f)
        require(klCoefficient.isFinite() && klCoefficient >= 0f)
        require(temperature.isFinite() && temperature in 0.1f..2f)
        require(ppoEpochs in 1..4)
        samples.forEach { sample ->
            require(sample.tokenIds.size >= 2)
            require(sample.firstTargetIndex in 0 until sample.tokenIds.size - 1)
            require(sample.behaviorLogProbabilities.size ==
                sample.tokenIds.size - sample.firstTargetIndex - 1)
            require(sample.behaviorLogProbabilities.all { it.isFinite() })
            require(sample.advantage.isFinite())
        }

        val result = synchronized(modelLock) {
            runtimeSafetyCheck()
            check(!checkpointRestoreBlocked) {
                "GRPO is blocked because the current checkpoint requires explicit recovery."
            }
            check(computeBackend.synchronizeAuthoritativeState()) {
                "Model and optimizer tensors must be synchronized before GRPO."
            }
            ensureVocabCapacity(tokenizer.vocabSize)
            val currentVocab = tokenizer.vocabSize
            val initialAdamStep = adamStep
            var lossSum = 0.0
            var lossCount = 0

            repeat(ppoEpochs) {
                runtimeSafetyCheck()
                if (config.gradientAccumulationEnabled) {
                    val accumulator = createBatchGradientAccumulator()
                    try {
                        for (sample in samples) {
                            runtimeSafetyCheck()
                            val loss = trainSingleWindow(
                                seq = sample.tokenIds,
                                currentVocab = currentVocab,
                                firstTargetIndex = sample.firstTargetIndex,
                                gradientAccumulator = accumulator,
                                policyObjective = PolicyGradientObjective(
                                    behaviorLogProbabilities = sample.behaviorLogProbabilities,
                                    advantage = sample.advantage,
                                    clipEpsilon = clipEpsilon,
                                    klCoefficient = klCoefficient,
                                    temperature = temperature
                                )
                            )
                            if (loss.isFinite()) {
                                lossSum += loss.toDouble()
                                lossCount++
                            }
                        }
                        if (accumulator.targetCount > 0) {
                            runtimeSafetyCheck()
                            applyAccumulatedGradients(accumulator)
                        }
                    } finally {
                        val resident = accumulator.resident
                        if (resident != null) {
                            VulkanTrainingBackend.discardResidentGradientAccumulator(resident)
                            accumulator.resident = null
                        }
                    }
                } else {
                    // Low-memory devices update one rollout at a time.
                    for (sample in samples) {
                        runtimeSafetyCheck()
                        val loss = trainSingleWindow(
                            seq = sample.tokenIds,
                            currentVocab = currentVocab,
                            firstTargetIndex = sample.firstTargetIndex,
                            policyObjective = PolicyGradientObjective(
                                behaviorLogProbabilities = sample.behaviorLogProbabilities,
                                advantage = sample.advantage,
                                clipEpsilon = clipEpsilon,
                                klCoefficient = klCoefficient,
                                temperature = temperature
                            )
                        )
                        if (loss.isFinite()) {
                            lossSum += loss.toDouble()
                            lossCount++
                        }
                    }
                }
            }

            GrpoOptimizerResult(
                meanPolicyLoss = if (lossCount > 0) (lossSum / lossCount).toFloat() else Float.NaN,
                responseCount = samples.size,
                targetTokenCount = samples.sumOf {
                    it.tokenIds.size - it.firstTargetIndex - 1
                },
                optimizerUpdates = (adamStep - initialAdamStep).coerceAtLeast(0)
            )
        }
        if (result.optimizerUpdates > 0) {
            check(saveCheckpoint()) {
                "GRPO optimizer updates completed, but checkpoint verification failed."
            }
        }
        return result
        } catch (failure: Throwable) {
            val restored = runCatching { loadCheckpointIfExists() }.getOrDefault(false)
            if (!restored) {
                checkpointStateVerified = false
                checkpointRestoreBlocked = true
                throw IllegalStateException(
                    "GRPO failed and the last verified checkpoint could not be restored. Further training is blocked.",
                    failure
                )
            }
            throw failure
        }
    }

    private fun computeCrossEntropyLoss(
        logits: Array<FloatArray>,
        sequence: IntArray,
        currentVocab: Int,
        firstTargetIndex: Int
    ): Float {
        require(sequence.size >= 2) { "A validation window must contain at least two tokens." }
        require(firstTargetIndex in 0 until sequence.size - 1) {
            "firstTargetIndex must identify at least one next-token target."
        }

        var totalLoss = 0f
        var validTargets = 0

        for (timeIndex in firstTargetIndex until sequence.size - 1) {
            val target = sequence[timeIndex + 1]
            if (target !in 0 until currentVocab) continue

            val row = logits[timeIndex]
            var maxLogit = -Float.MAX_VALUE
            for (vocabularyIndex in 0 until currentVocab) {
                if (row[vocabularyIndex] > maxLogit) {
                    maxLogit = row[vocabularyIndex]
                }
            }

            var sumExp = 0f
            for (vocabularyIndex in 0 until currentVocab) {
                sumExp += exp(row[vocabularyIndex] - maxLogit)
            }

            val logProbability =
                (row[target] - maxLogit) - ln(max(sumExp, 1e-9f))
            val loss = -logProbability
            if (loss.isFinite()) {
                totalLoss += loss
                validTargets++
            }
        }

        return if (validTargets > 0) totalLoss / validTargets else Float.NaN
    }

    private fun trainSingleWindow(
        seq: IntArray,
        currentVocab: Int,
        updateParameters: Boolean = true,
        firstTargetIndex: Int = 0,
        gradientProbe: GradientProbe? = null,
        gradientAccumulator: BatchGradientAccumulator? = null,
        policyObjective: PolicyGradientObjective? = null
    ): Float {
        val seqLen = seq.size
        if (seqLen < 2) return Float.NaN

        val hostDirectParameters = ArrayList<Float16ParameterArray>(2 + layerCount * 9)
        hostDirectParameters.add(wEmbed)
        hostDirectParameters.add(finalNormScale)
        for (block in blocks) {
            // The batched backward path forms effective Q/K/V input projections on
            // the host. Keep only these directly-read matrices plus LoRA synchronized;
            // the remaining dense matrices stay GPU-resident and are not read back.
            hostDirectParameters.add(block.wQ)
            hostDirectParameters.add(block.wK)
            hostDirectParameters.add(block.wV)
            hostDirectParameters.add(block.attentionNormScale)
            hostDirectParameters.add(block.feedForwardNormScale)
            if (block.loraQa.size > 0) hostDirectParameters.add(block.loraQa)
            if (block.loraQb.size > 0) hostDirectParameters.add(block.loraQb)
            if (block.loraVa.size > 0) hostDirectParameters.add(block.loraVa)
            if (block.loraVb.size > 0) hostDirectParameters.add(block.loraVb)
        }
        check(VulkanTrainingBackend.synchronizeModelParameterTensors(hostDirectParameters)) {
            "GPU-resident embedding or LoRA weights could not be recovered before host-side training operations."
        }

        val advancesOptimizerStep = updateParameters && gradientAccumulator == null
        val nextAdamStep = if (advancesOptimizerStep) Math.addExact(adamStep, 1) else adamStep
        val lr = if (advancesOptimizerStep) {
            optimizerConfig.baseLearningRate / (1f + optimizerConfig.learningRateDecay * nextAdamStep)
        } else {
            0f
        }
        val embedScale = sqrt(dModel.toFloat())

        // ============================= FORWARD =============================
        val x = Array(seqLen) { FloatArray(dModel) }
        val logits = Array(seqLen) { FloatArray(currentVocab) }

        for (t in 0 until seqLen) {
            computeTokenEmbedding(seq[t], embedScale, x[t])
        }

        class LayerForward(seqLen: Int, dModel: Int, dFf: Int, loraRank: Int, nHeads: Int) {
            val q = Array(seqLen) { FloatArray(dModel) }
            val k = Array(seqLen) { FloatArray(dModel) }
            val v = Array(seqLen) { FloatArray(dModel) }
            val mQ = Array(seqLen) { FloatArray(loraRank) }
            val mV = Array(seqLen) { FloatArray(loraRank) }
            val attnWeights = Array(nHeads) { Array(seqLen) { FloatArray(seqLen) } }
            val attentionInputNorm = Array(seqLen) { FloatArray(dModel) }
            val attnOut = Array(seqLen) { FloatArray(dModel) }
            val h1PreLN = Array(seqLen) { FloatArray(dModel) }
            val h1 = Array(seqLen) { FloatArray(dModel) }
            val gate = Array(seqLen) { FloatArray(dFf) }
            val up = Array(seqLen) { FloatArray(dFf) }
            val act = Array(seqLen) { FloatArray(dFf) }
            val h2PreLN = Array(seqLen) { FloatArray(dModel) }
            val h2 = Array(seqLen) { FloatArray(dModel) }
        }

        val layerForwards = Array(layerCount) {
            LayerForward(seqLen, dModel, dFf, loraRank, nHeads)
        }

        for (layer in 0 until layerCount) {
            val b = blocks[layer]
            val lf = layerForwards[layer]
            val layerInput = if (layer == 0) x else layerForwards[layer - 1].h2
            for (time in 0 until seqLen) {
                ArgusRmsNorm.normalize(layerInput[time], b.attentionNormScale, lf.attentionInputNorm[time])
            }

            computeBatchedLinear(
                inputs = arrayOf(lf.attentionInputNorm, lf.attentionInputNorm, lf.attentionInputNorm),
                weights = arrayOf(b.wQ, b.wK, b.wV),
                outputs = arrayOf(lf.q, lf.k, lf.v),
                inputColumns = dModel,
                outputColumns = dModel
            )

            for (t in 0 until seqLen) {
                addLoraProjection(lf.attentionInputNorm[t], b.loraQa, b.loraQb, dModel, dModel, loraRank, lf.mQ[t], lf.q[t])
                addLoraProjection(lf.attentionInputNorm[t], b.loraVa, b.loraVb, dModel, dModel, loraRank, lf.mV[t], lf.v[t])
            }

            // Rotary position embedding: rotate queries and keys in place, per
            // head and position, before any attention path consumes them. The
            // resident Vulkan graph packs these same host rows into its arena,
            // so the GPU and Kotlin paths score identical rotated vectors.
            RotaryPositionEncoding.rotateRowsInPlace(lf.q, nHeads, headDim)
            RotaryPositionEncoding.rotateRowsInPlace(lf.k, nHeads, headDim)

            val residentAttentionCompleted = VulkanTrainingBackend.tryApplyResidentAttention(
                queryRows = lf.q,
                keyRows = lf.k,
                valueRows = lf.v,
                residualRows = layerInput,
                outputWeights = b.wO,
                attentionWeights = lf.attnWeights,
                attentionOutputRows = lf.attnOut,
                projectedOutputRows = lf.h1PreLN,
                normalizedOutputRows = lf.h1,
                modelWidth = dModel,
                headCount = nHeads
            )
            if (!residentAttentionCompleted) {
                for (h in 0 until nHeads) {
                    val hOffset = h * headDim
                    for (i in 0 until seqLen) {
                        var maxScore = -Float.MAX_VALUE
                        for (j in 0..i) {
                            var dot = 0f
                            for (d in 0 until headDim) dot += lf.q[i][hOffset + d] * lf.k[j][hOffset + d]
                            val sc = dot * scale
                            lf.attnWeights[h][i][j] = sc
                            if (sc > maxScore) maxScore = sc
                        }
                        var sumExp = 0f
                        for (j in 0..i) {
                            val e = exp(lf.attnWeights[h][i][j] - maxScore)
                            lf.attnWeights[h][i][j] = e; sumExp += e
                        }
                        val invSum = 1.0f / max(sumExp, 1e-9f)
                        for (j in 0..i) lf.attnWeights[h][i][j] *= invSum
                        for (d in 0 until headDim) {
                            var weightedV = 0f
                            for (j in 0..i) weightedV += lf.attnWeights[h][i][j] * lf.v[j][hOffset + d]
                            lf.attnOut[i][hOffset + d] = weightedV
                        }
                    }
                }
    
    
                computeLinearBatch(lf.attnOut, b.wO, dModel, dModel, lf.h1PreLN)
                for (t in 0 until seqLen) {
                    for (d in 0 until dModel) lf.h1PreLN[t][d] += layerInput[t][d]
                }
            }
            for (time in 0 until seqLen) {
                ArgusRmsNorm.normalize(lf.h1PreLN[time], b.feedForwardNormScale, lf.h1[time])
            }

            computeLinearBatch(lf.h1, b.wGate, dModel, dFf, lf.gate)
            computeLinearBatch(lf.h1, b.wUp, dModel, dFf, lf.up)
            val residentSwiGluCompleted = VulkanTrainingBackend.tryApplyResidentSwiGlu(
                gateRows = lf.gate,
                upRows = lf.up,
                outputRows = lf.act
            )
            if (!residentSwiGluCompleted) {
                for (time in 0 until seqLen) {
                    for (dimension in 0 until dFf) {
                        val sigmoid = 1.0f / (1.0f + exp(-lf.gate[time][dimension]))
                        lf.act[time][dimension] =
                            (lf.gate[time][dimension] * sigmoid) * lf.up[time][dimension]
                    }
                }
            }

            computeLinearBatch(lf.act, b.wDown, dFf, dModel, lf.h2PreLN)
            for (time in 0 until seqLen) {
                for (dimension in 0 until dModel) {
                    lf.h2PreLN[time][dimension] += lf.h1PreLN[time][dimension]
                }
                System.arraycopy(lf.h2PreLN[time], 0, lf.h2[time], 0, dModel)
            }
        }

        val lastHiddenRaw = layerForwards[layerCount - 1].h2
        val lastHidden = Array(seqLen) { FloatArray(dModel) }
        for (time in 0 until seqLen) {
            ArgusRmsNorm.normalize(lastHiddenRaw[time], finalNormScale, lastHidden[time])
        }
        computeLinearBatch(
            inputs = lastHidden,
            weights = wHead,
            inputColumns = dModel,
            outputColumns = currentVocab,
            outputs = logits,
            transposeWeights = true
        )

        // ============================ BACKWARD ============================
        if (!updateParameters && gradientProbe == null) {
            return computeCrossEntropyLoss(
                logits = logits,
                sequence = seq,
                currentVocab = currentVocab,
                firstTargetIndex = firstTargetIndex
            )
        }

        var totalLoss = 0f
        var validSteps = 0
        require(firstTargetIndex in 0 until seqLen - 1) {
            "firstTargetIndex must identify at least one next-token target."
        }

        val gradWHead = FloatArray(currentVocab * dModel)
        val gradWEmbed = FloatArray(vocabCap * dModel)
        val gradFinalNormScale = FloatArray(dModel)

        class LayerGradients(dModel: Int, dFf: Int, loraRank: Int) {
            val gradWDown = FloatArray(dFf * dModel)
            val gradWUp = FloatArray(dModel * dFf)
            val gradWGate = FloatArray(dModel * dFf)
            val gradWO = FloatArray(dModel * dModel)
            val gradWQ = FloatArray(dModel * dModel)
            val gradWK = FloatArray(dModel * dModel)
            val gradWV = FloatArray(dModel * dModel)
            val gradAttentionNormScale = FloatArray(dModel)
            val gradFeedForwardNormScale = FloatArray(dModel)
            val gradLoraQa = FloatArray(dModel * loraRank)
            val gradLoraQb = FloatArray(loraRank * dModel)
            val gradLoraVa = FloatArray(dModel * loraRank)
            val gradLoraVb = FloatArray(loraRank * dModel)
        }
        val layerGrads = Array(layerCount) { LayerGradients(dModel, dFf, loraRank) }

        val dLogits = Array(seqLen) { FloatArray(currentVocab) }

        if (policyObjective == null) {
            // (1) Fused causal cross-entropy and output-head gradient.
            val targetRows = FloatArray(seqLen) { row ->
                if (row + 1 < seqLen) seq[row + 1].toFloat() else 0.0f
            }
            val stagedLogitGradient = FloatArray(Math.multiplyExact(seqLen, currentVocab))
            val rowLossStatistics = FloatArray(Math.multiplyExact(seqLen, 2))
            val crossEntropyOnGpu = VulkanTrainingBackend.isResidentBackwardAvailable &&
                VulkanTrainingBackend.tryRunResidentBackward(
                    operation = VulkanTrainingBackend.BACKWARD_CROSS_ENTROPY,
                    rows = seqLen,
                    columns = currentVocab,
                    sequenceLength = firstTargetIndex,
                    inputs = arrayOf(flattenRows(logits), targetRows, null),
                    outputs = arrayOf(stagedLogitGradient, rowLossStatistics)
                )
            if (crossEntropyOnGpu) {
                for (time in 0 until seqLen) {
                    System.arraycopy(
                        stagedLogitGradient,
                        time * currentVocab,
                        dLogits[time],
                        0,
                        currentVocab
                    )
                    val statisticOffset = time * 2
                    totalLoss += rowLossStatistics[statisticOffset]
                    validSteps += rowLossStatistics[statisticOffset + 1].toInt()
                }
            } else {
                // Numerically equivalent fallback for unsupported or failed Vulkan dispatch.
                for (t in firstTargetIndex until seqLen - 1) {
                    val target = seq[t + 1]
                    if (target !in 0 until currentVocab) continue
    
                    val logitRow = logits[t]
                    var maxLogit = -Float.MAX_VALUE
                    for (vocabIndex in 0 until currentVocab) {
                        if (logitRow[vocabIndex] > maxLogit) maxLogit = logitRow[vocabIndex]
                    }
    
                    var sumExp = 0f
                    for (vocabIndex in 0 until currentVocab) {
                        sumExp += exp(logitRow[vocabIndex] - maxLogit)
                    }
    
                    val logProbability =
                        (logitRow[target] - maxLogit) - ln(max(sumExp, 1e-9f))
                    val loss = -logProbability
                    if (loss.isFinite()) {
                        totalLoss += loss
                        validSteps++
                    }
    
                    val inverseSumExp = 1f / max(sumExp, 1e-9f)
                    for (vocabIndex in 0 until currentVocab) {
                        val probability = exp(logitRow[vocabIndex] - maxLogit) * inverseSumExp
                        val gradient = if (vocabIndex == target) probability - 1f else probability
                        dLogits[t][vocabIndex] = gradient
                    }
                }
            }
    
    
        } else {
            require(policyObjective.behaviorLogProbabilities.size == seqLen - firstTargetIndex - 1)
            val temp = policyObjective.temperature.coerceAtLeast(0.1f)
            for (timeIndex in firstTargetIndex until seqLen - 1) {
                val target = seq[timeIndex + 1]
                if (target !in 0 until currentVocab) continue
                val row = logits[timeIndex]
                var maximum = -Float.MAX_VALUE
                for (vocabularyIndex in 0 until currentVocab) {
                    maximum = max(maximum, row[vocabularyIndex] / temp)
                }
                val probabilities = FloatArray(currentVocab)
                var denominator = 0f
                for (vocabularyIndex in 0 until currentVocab) {
                    val probability = exp((row[vocabularyIndex] / temp - maximum).coerceIn(-50f, 50f))
                    probabilities[vocabularyIndex] = probability
                    denominator += probability
                }
                if (!denominator.isFinite() || denominator <= 0f) continue
                for (vocabularyIndex in 0 until currentVocab) probabilities[vocabularyIndex] /= denominator

                val offset = timeIndex - firstTargetIndex
                val oldLogProbability = policyObjective.behaviorLogProbabilities[offset]
                val currentLogProbability = (row[target] / temp - maximum) - ln(denominator)
                val tokenObjective = calculateGrpoTokenObjective(
                    oldLogProbability = oldLogProbability,
                    currentLogProbability = currentLogProbability,
                    advantage = policyObjective.advantage,
                    clipEpsilon = policyObjective.clipEpsilon,
                    klCoefficient = policyObjective.klCoefficient
                )
                if (!tokenObjective.loss.isFinite()) continue
                totalLoss += tokenObjective.loss
                validSteps++

                val lossDerivativeByLogProbability =
                    tokenObjective.derivativeWrtCurrentLogProbability
                for (vocabularyIndex in 0 until currentVocab) {
                    val derivative = if (vocabularyIndex == target) {
                        1f - probabilities[vocabularyIndex]
                    } else {
                        -probabilities[vocabularyIndex]
                    }
                    dLogits[timeIndex][vocabularyIndex] =
                        lossDerivativeByLogProbability * derivative / temp
                }
            }
        }

        val dL_dFinalNorm = Array(seqLen) { FloatArray(dModel) }
        computeLinearBatch(
            inputs = dLogits,
            weights = wHead,
            inputColumns = currentVocab,
            outputColumns = dModel,
            outputs = dL_dFinalNorm
        )
        val dL_dh2Raw = Array(seqLen) { FloatArray(dModel) }
        for (time in 0 until seqLen - 1) {
            ArgusRmsNorm.backward(
                input = lastHiddenRaw[time],
                scale = finalNormScale,
                outputGradient = dL_dFinalNorm[time],
                inputGradient = dL_dh2Raw[time],
                scaleGradient = gradFinalNormScale
            )
        }

        val dLogitsByVocab = Array(currentVocab) { vocabIndex ->
            FloatArray(seqLen) { timeIndex -> dLogits[timeIndex][vocabIndex] }
        }
        val hiddenRows = flattenRows(lastHidden)
        val gradWHeadRows = Array(currentVocab) { FloatArray(dModel) }
        computeLinearBatch(
            inputs = dLogitsByVocab,
            weights = hiddenRows,
            inputColumns = seqLen,
            outputColumns = dModel,
            outputs = gradWHeadRows
        )
        for (vocabIndex in 0 until currentVocab) {
            System.arraycopy(
                gradWHeadRows[vocabIndex],
                0,
                gradWHead,
                vocabIndex * dModel,
                dModel
            )
        }

        var incomingGrad = dL_dh2Raw

        // (2) Reverse Backpropagation through Transformer Blocks
        for (layer in layerCount - 1 downTo 0) {
            val b = blocks[layer]
            val lf = layerForwards[layer]
            val lg = layerGrads[layer]
            val layerInput = if (layer == 0) x else layerForwards[layer - 1].h2

            val dL_dh2PreLN = incomingGrad
            val dL_dh1PreLN = Array(seqLen) { FloatArray(dModel) }
            val dL_dattnOut = Array(seqLen) { FloatArray(dModel) }
            val dQ = Array(seqLen) { FloatArray(dModel) }
            val dK = Array(seqLen) { FloatArray(dModel) }
            val dV = Array(seqLen) { FloatArray(dModel) }

            val dActRows = Array(seqLen) { FloatArray(dFf) }
            computeLinearBatch(
                inputs = dL_dh2PreLN,
                weights = b.wDown,
                inputColumns = dModel,
                outputColumns = dFf,
                outputs = dActRows,
                transposeWeights = true
            )

            val dUpRows = Array(seqLen) { FloatArray(dFf) }
            val dGateRows = Array(seqLen) { FloatArray(dFf) }
            val backwardRows = seqLen - 1
            val swigluElementCount = Math.multiplyExact(backwardRows, dFf)
            val stagedGateGradient = FloatArray(swigluElementCount)
            val stagedUpGradient = FloatArray(swigluElementCount)
            val swigluBackwardOnGpu = VulkanTrainingBackend.isResidentBackwardAvailable &&
                VulkanTrainingBackend.tryRunResidentBackward(
                    operation = VulkanTrainingBackend.BACKWARD_SWIGLU,
                    rows = backwardRows,
                    columns = dFf,
                    sequenceLength = 0,
                    inputs = arrayOf(
                        flattenRows(Array(backwardRows) { row -> lf.gate[row] }),
                        flattenRows(Array(backwardRows) { row -> lf.up[row] }),
                        flattenRows(Array(backwardRows) { row -> dActRows[row] })
                    ),
                    outputs = arrayOf(stagedGateGradient, stagedUpGradient)
                )
            if (swigluBackwardOnGpu) {
                for (row in 0 until backwardRows) {
                    System.arraycopy(stagedGateGradient, row * dFf, dGateRows[row], 0, dFf)
                    System.arraycopy(stagedUpGradient, row * dFf, dUpRows[row], 0, dFf)
                }
            } else {
                for (t in 0 until backwardRows) {
                    for (dimension in 0 until dFf) {
                        val sigmoid = 1.0f / (1.0f + exp(-lf.gate[t][dimension]))
                        val swish = lf.gate[t][dimension] * sigmoid
                        val dActValue = dActRows[t][dimension]
                        dUpRows[t][dimension] = dActValue * swish
                        val dSwish = dActValue * lf.up[t][dimension]
                        dGateRows[t][dimension] =
                            dSwish * (sigmoid * (1f + lf.gate[t][dimension] * (1f - sigmoid)))
                    }
                }
            }

            val actTransposed = transposeRows(lf.act)
            val gradWDownRows = Array(dFf) { FloatArray(dModel) }
            computeLinearBatch(
                inputs = actTransposed,
                weights = flattenRows(dL_dh2PreLN),
                inputColumns = seqLen,
                outputColumns = dModel,
                outputs = gradWDownRows
            )
            for (row in gradWDownRows.indices) {
                System.arraycopy(gradWDownRows[row], 0, lg.gradWDown, row * dModel, dModel)
            }

            val h1Transposed = transposeRows(lf.h1)
            val gradWUpRows = Array(dModel) { FloatArray(dFf) }
            computeLinearBatch(
                inputs = h1Transposed,
                weights = flattenRows(dUpRows),
                inputColumns = seqLen,
                outputColumns = dFf,
                outputs = gradWUpRows
            )
            for (row in gradWUpRows.indices) {
                System.arraycopy(gradWUpRows[row], 0, lg.gradWUp, row * dFf, dFf)
            }

            val gradWGateRows = Array(dModel) { FloatArray(dFf) }
            computeLinearBatch(
                inputs = h1Transposed,
                weights = flattenRows(dGateRows),
                inputColumns = seqLen,
                outputColumns = dFf,
                outputs = gradWGateRows
            )
            for (row in gradWGateRows.indices) {
                System.arraycopy(gradWGateRows[row], 0, lg.gradWGate, row * dFf, dFf)
            }

            val dHiddenFromGate = Array(seqLen) { FloatArray(dModel) }
            computeLinearBatch(
                inputs = dGateRows,
                weights = b.wGate,
                inputColumns = dFf,
                outputColumns = dModel,
                outputs = dHiddenFromGate,
                transposeWeights = true
            )

            val dHiddenFromUp = Array(seqLen) { FloatArray(dModel) }
            computeLinearBatch(
                inputs = dUpRows,
                weights = b.wUp,
                inputColumns = dFf,
                outputColumns = dModel,
                outputs = dHiddenFromUp,
                transposeWeights = true
            )

            val feedForwardNormGradient = Array(seqLen) { FloatArray(dModel) }
            for (time in 0 until seqLen - 1) {
                for (dimension in 0 until dModel) {
                    feedForwardNormGradient[time][dimension] =
                        dHiddenFromGate[time][dimension] + dHiddenFromUp[time][dimension]
                }
                ArgusRmsNorm.backward(
                    input = lf.h1PreLN[time],
                    scale = b.feedForwardNormScale,
                    outputGradient = feedForwardNormGradient[time],
                    inputGradient = dL_dh1PreLN[time],
                    scaleGradient = lg.gradFeedForwardNormScale
                )
                for (dimension in 0 until dModel) {
                    dL_dh1PreLN[time][dimension] += dL_dh2PreLN[time][dimension]
                }
            }

            val attentionBackwardRows = seqLen - 1
            val attentionOutputRows = Array(attentionBackwardRows) { row -> lf.attnOut[row] }
            val outputProjectionGradientRows =
                Array(attentionBackwardRows) { row -> dL_dh1PreLN[row] }

            val gradWORows = Array(dModel) { FloatArray(dModel) }
            computeLinearBatch(
                inputs = transposeRows(attentionOutputRows),
                weights = flattenRows(outputProjectionGradientRows),
                inputColumns = attentionBackwardRows,
                outputColumns = dModel,
                outputs = gradWORows
            )
            System.arraycopy(flattenRows(gradWORows), 0, lg.gradWO, 0, lg.gradWO.size)

            val attentionInputGradientRows =
                Array(attentionBackwardRows) { FloatArray(dModel) }
            computeLinearBatch(
                inputs = outputProjectionGradientRows,
                weights = b.wO,
                inputColumns = dModel,
                outputColumns = dModel,
                outputs = attentionInputGradientRows,
                transposeWeights = true
            )
            for (time in 0 until attentionBackwardRows) {
                System.arraycopy(
                    attentionInputGradientRows[time],
                    0,
                    dL_dattnOut[time],
                    0,
                    dModel
                )
            }

            val attentionGradientByHead = Array(nHeads) { head ->
                val headOffset = head * headDim
                Array(seqLen) { time ->
                    FloatArray(headDim) { dimension ->
                        dL_dattnOut[time][headOffset + dimension]
                    }
                }
            }
            val queryRowsByHead = Array(nHeads) { head ->
                val headOffset = head * headDim
                Array(seqLen) { time ->
                    FloatArray(headDim) { dimension -> lf.q[time][headOffset + dimension] }
                }
            }
            val keyRowsByHead = Array(nHeads) { head ->
                val headOffset = head * headDim
                Array(seqLen) { time ->
                    FloatArray(headDim) { dimension -> lf.k[time][headOffset + dimension] }
                }
            }
            val valueRowsByHead = Array(nHeads) { head ->
                val headOffset = head * headDim
                Array(seqLen) { time ->
                    FloatArray(headDim) { dimension -> lf.v[time][headOffset + dimension] }
                }
            }

            val transposedAttentionByHead = Array(nHeads) { head ->
                Array(seqLen) { keyIndex ->
                    FloatArray(seqLen) { queryIndex ->
                        if (queryIndex >= keyIndex) {
                            lf.attnWeights[head][queryIndex][keyIndex]
                        } else {
                            0f
                        }
                    }
                }
            }
            val dValueByHead = Array(nHeads) { Array(seqLen) { FloatArray(headDim) } }
            computeBatchedLinear(
                inputs = transposedAttentionByHead,
                weights = Array(nHeads) { head -> flattenRows(attentionGradientByHead[head]) },
                outputs = dValueByHead,
                inputColumns = seqLen,
                outputColumns = headDim
            )

            val dWeightsByHead = Array(nHeads) { Array(seqLen) { FloatArray(seqLen) } }
            computeBatchedLinear(
                inputs = attentionGradientByHead,
                weights = Array(nHeads) { head -> flattenRows(valueRowsByHead[head]) },
                outputs = dWeightsByHead,
                inputColumns = headDim,
                outputColumns = seqLen,
                transposeWeights = true
            )

            val dScoreByHead = Array(nHeads) { Array(seqLen) { FloatArray(seqLen) } }
            val softmaxBackwardRows = Math.multiplyExact(nHeads, attentionBackwardRows)
            val flattenedProbabilities = FloatArray(
                Math.multiplyExact(softmaxBackwardRows, seqLen)
            )
            val flattenedProbabilityGradients = FloatArray(flattenedProbabilities.size)
            for (head in 0 until nHeads) {
                for (query in 0 until attentionBackwardRows) {
                    val flatRow = head * attentionBackwardRows + query
                    System.arraycopy(
                        lf.attnWeights[head][query],
                        0,
                        flattenedProbabilities,
                        flatRow * seqLen,
                        seqLen
                    )
                    System.arraycopy(
                        dWeightsByHead[head][query],
                        0,
                        flattenedProbabilityGradients,
                        flatRow * seqLen,
                        seqLen
                    )
                }
            }
            val flattenedScoreGradients = FloatArray(flattenedProbabilities.size)
            val softmaxBackwardOnGpu = VulkanTrainingBackend.isResidentBackwardAvailable &&
                VulkanTrainingBackend.tryRunResidentBackward(
                    operation = VulkanTrainingBackend.BACKWARD_CAUSAL_SOFTMAX,
                    rows = softmaxBackwardRows,
                    columns = seqLen,
                    sequenceLength = seqLen,
                    inputs = arrayOf(
                        flattenedProbabilities,
                        flattenedProbabilityGradients,
                        null
                    ),
                    outputs = arrayOf(flattenedScoreGradients),
                    scale = scale
                )
            if (softmaxBackwardOnGpu) {
                for (head in 0 until nHeads) {
                    for (query in 0 until attentionBackwardRows) {
                        val flatRow = (head * attentionBackwardRows + query) * seqLen
                        System.arraycopy(
                            flattenedScoreGradients,
                            flatRow,
                            dScoreByHead[head][query],
                            0,
                            seqLen
                        )
                    }
                }
            } else {
                for (head in 0 until nHeads) {
                    for (queryIndex in 0 until seqLen) {
                        var weightedGradient = 0f
                        for (keyIndex in 0..queryIndex) {
                            weightedGradient +=
                                lf.attnWeights[head][queryIndex][keyIndex] *
                                dWeightsByHead[head][queryIndex][keyIndex]
                        }
                        for (keyIndex in 0..queryIndex) {
                            dScoreByHead[head][queryIndex][keyIndex] =
                                lf.attnWeights[head][queryIndex][keyIndex] *
                                (dWeightsByHead[head][queryIndex][keyIndex] - weightedGradient) *
                                scale
                        }
                    }
                }
            }

            val dQueryByHead = Array(nHeads) { Array(seqLen) { FloatArray(headDim) } }
            computeBatchedLinear(
                inputs = dScoreByHead,
                weights = Array(nHeads) { head -> flattenRows(keyRowsByHead[head]) },
                outputs = dQueryByHead,
                inputColumns = seqLen,
                outputColumns = headDim
            )

            val transposedDScoreByHead = Array(nHeads) { head ->
                transposeRows(dScoreByHead[head])
            }
            val dKeyByHead = Array(nHeads) { Array(seqLen) { FloatArray(headDim) } }
            computeBatchedLinear(
                inputs = transposedDScoreByHead,
                weights = Array(nHeads) { head -> flattenRows(queryRowsByHead[head]) },
                outputs = dKeyByHead,
                inputColumns = seqLen,
                outputColumns = headDim
            )

            for (head in 0 until nHeads) {
                val headOffset = head * headDim
                for (time in 0 until seqLen) {
                    System.arraycopy(dQueryByHead[head][time], 0, dQ[time], headOffset, headDim)
                    System.arraycopy(dKeyByHead[head][time], 0, dK[time], headOffset, headDim)
                    System.arraycopy(dValueByHead[head][time], 0, dV[time], headOffset, headDim)
                }
            }

            // The score gradients above are derivatives with respect to the
            // rotated queries and keys. Rotary rotation is orthogonal, so its
            // exact adjoint is the inverse rotation: applying it to dQ and dK
            // yields the gradients for the unrotated projections that feed the
            // Q/K weight gradients and the layer-input gradient below.
            RotaryPositionEncoding.rotateRowsInPlace(dQ, nHeads, headDim, inverse = true)
            RotaryPositionEncoding.rotateRowsInPlace(dK, nHeads, headDim, inverse = true)

            val inputRowsForGradient = Array(attentionBackwardRows) { row -> lf.attentionInputNorm[row] }
            val transposedInputRows = transposeRows(inputRowsForGradient)
            val queryGradientRows = Array(attentionBackwardRows) { row -> dQ[row] }
            val keyGradientRows = Array(attentionBackwardRows) { row -> dK[row] }
            val valueGradientRows = Array(attentionBackwardRows) { row -> dV[row] }

            val qkvGradientOutputs = Array(3) { Array(dModel) { FloatArray(dModel) } }
            computeBatchedLinear(
                inputs = arrayOf(transposedInputRows, transposedInputRows, transposedInputRows),
                weights = arrayOf(
                    flattenRows(queryGradientRows),
                    flattenRows(keyGradientRows),
                    flattenRows(valueGradientRows)
                ),
                outputs = qkvGradientOutputs,
                inputColumns = attentionBackwardRows,
                outputColumns = dModel
            )
            System.arraycopy(flattenRows(qkvGradientOutputs[0]), 0, lg.gradWQ, 0, lg.gradWQ.size)
            System.arraycopy(flattenRows(qkvGradientOutputs[1]), 0, lg.gradWK, 0, lg.gradWK.size)
            System.arraycopy(flattenRows(qkvGradientOutputs[2]), 0, lg.gradWV, 0, lg.gradWV.size)

            // LoRA B gradients: M^T × dProjection.
            val queryMidRows = Array(attentionBackwardRows) { row -> lf.mQ[row] }
            val valueMidRows = Array(attentionBackwardRows) { row -> lf.mV[row] }
            val queryMidGradientB = Array(loraRank) { FloatArray(dModel) }
            val valueMidGradientB = Array(loraRank) { FloatArray(dModel) }
            computeLinearBatch(
                inputs = transposeRows(queryMidRows),
                weights = flattenRows(queryGradientRows),
                inputColumns = attentionBackwardRows,
                outputColumns = dModel,
                outputs = queryMidGradientB
            )
            computeLinearBatch(
                inputs = transposeRows(valueMidRows),
                weights = flattenRows(valueGradientRows),
                inputColumns = attentionBackwardRows,
                outputColumns = dModel,
                outputs = valueMidGradientB
            )
            System.arraycopy(flattenRows(queryMidGradientB), 0, lg.gradLoraQb, 0, lg.gradLoraQb.size)
            System.arraycopy(flattenRows(valueMidGradientB), 0, lg.gradLoraVb, 0, lg.gradLoraVb.size)

            // LoRA A gradients and the low-rank contribution to dLayerInput.
            val queryRankGradients = Array(attentionBackwardRows) { FloatArray(loraRank) }
            val valueRankGradients = Array(attentionBackwardRows) { FloatArray(loraRank) }
            computeLinearBatch(
                inputs = queryGradientRows,
                weights = b.loraQb,
                inputColumns = dModel,
                outputColumns = loraRank,
                outputs = queryRankGradients,
                transposeWeights = true
            )
            computeLinearBatch(
                inputs = valueGradientRows,
                weights = b.loraVb,
                inputColumns = dModel,
                outputColumns = loraRank,
                outputs = valueRankGradients,
                transposeWeights = true
            )

            val layerInputTranspose = transposeRows(inputRowsForGradient)
            val queryGradientA = Array(dModel) { FloatArray(loraRank) }
            val valueGradientA = Array(dModel) { FloatArray(loraRank) }
            computeLinearBatch(
                inputs = layerInputTranspose,
                weights = flattenRows(queryRankGradients),
                inputColumns = attentionBackwardRows,
                outputColumns = loraRank,
                outputs = queryGradientA
            )
            computeLinearBatch(
                inputs = layerInputTranspose,
                weights = flattenRows(valueRankGradients),
                inputColumns = attentionBackwardRows,
                outputColumns = loraRank,
                outputs = valueGradientA
            )
            System.arraycopy(flattenRows(queryGradientA), 0, lg.gradLoraQa, 0, lg.gradLoraQa.size)
            System.arraycopy(flattenRows(valueGradientA), 0, lg.gradLoraVa, 0, lg.gradLoraVa.size)

            val queryLoRaInputGradient = Array(attentionBackwardRows) { FloatArray(dModel) }
            val valueLoRaInputGradient = Array(attentionBackwardRows) { FloatArray(dModel) }
            computeLinearBatch(
                inputs = queryRankGradients,
                weights = b.loraQa,
                inputColumns = loraRank,
                outputColumns = dModel,
                outputs = queryLoRaInputGradient,
                transposeWeights = true
            )
            computeLinearBatch(
                inputs = valueRankGradients,
                weights = b.loraVa,
                inputColumns = loraRank,
                outputColumns = dModel,
                outputs = valueLoRaInputGradient,
                transposeWeights = true
            )

            // Base Q/K/V and LoRA input gradients are dispatched as separate Vulkan
            // products. This avoids materializing effective Q/V matrices on the host.
            val inputGradientByProjection =
                Array(3) { Array(attentionBackwardRows) { FloatArray(dModel) } }
            computeBatchedLinear(
                inputs = arrayOf(queryGradientRows, keyGradientRows, valueGradientRows),
                weights = arrayOf(b.wQ, b.wK, b.wV),
                outputs = inputGradientByProjection,
                inputColumns = dModel,
                outputColumns = dModel,
                transposeWeights = true
            )

            val dLayerInput = Array(seqLen) { FloatArray(dModel) }
            val attentionNormGradient = FloatArray(dModel)
            for (time in 0 until attentionBackwardRows) {
                val queryInputGradient = inputGradientByProjection[0][time]
                val keyInputGradient = inputGradientByProjection[1][time]
                val valueInputGradient = inputGradientByProjection[2][time]
                for (dimension in 0 until dModel) {
                    attentionNormGradient[dimension] =
                        queryInputGradient[dimension] +
                        keyInputGradient[dimension] +
                        valueInputGradient[dimension] +
                        queryLoRaInputGradient[time][dimension] +
                        valueLoRaInputGradient[time][dimension]
                }
                ArgusRmsNorm.backward(
                    input = layerInput[time],
                    scale = b.attentionNormScale,
                    outputGradient = attentionNormGradient,
                    inputGradient = dLayerInput[time],
                    scaleGradient = lg.gradAttentionNormScale
                )
                for (dimension in 0 until dModel) {
                    dLayerInput[time][dimension] += dL_dh1PreLN[time][dimension]
                }
            }

            if (layer > 0) {
                incomingGrad = dLayerInput
            } else {
                val embeddingBackwardTokens = FloatArray(attentionBackwardRows) { row ->
                    seq[row].toFloat()
                }
                val embeddingInputGradients = flattenRows(
                    Array(attentionBackwardRows) { row -> dLayerInput[row] }
                )
                val embeddingGradientOnGpu = VulkanTrainingBackend.isResidentBackwardAvailable &&
                    VulkanTrainingBackend.tryRunResidentBackward(
                        operation = VulkanTrainingBackend.BACKWARD_EMBEDDING_GRADIENT,
                        rows = vocabCap,
                        columns = dModel,
                        sequenceLength = attentionBackwardRows,
                        inputs = arrayOf(
                            embeddingBackwardTokens,
                            embeddingInputGradients,
                            null
                        ),
                        outputs = arrayOf(gradWEmbed),
                        scale = embedScale
                    )
                if (!embeddingGradientOnGpu) {
                    for (time in 0 until attentionBackwardRows) {
                        val token = seq[time]
                        if (token !in 0 until vocabCap) continue
                        val embeddingOffset = token * dModel
                        for (dimension in 0 until dModel) {
                            gradWEmbed[embeddingOffset + dimension] +=
                                dLayerInput[time][dimension] * embedScale
                        }
                    }
                }
            }
        }

        // ==================== GLOBAL GRADIENT CLIPPING & ADAM STEP ====================
        val stepDiv = max(validSteps, 1).toFloat()
        normalizeGradient(gradWHead, stepDiv)
        normalizeGradient(gradWEmbed, stepDiv)
        normalizeGradient(gradFinalNormScale, stepDiv)
        for (lg in layerGrads) {
            normalizeGradient(lg.gradWDown, stepDiv)
            normalizeGradient(lg.gradWUp, stepDiv)
            normalizeGradient(lg.gradWGate, stepDiv)
            normalizeGradient(lg.gradWO, stepDiv)
            normalizeGradient(lg.gradWQ, stepDiv)
            normalizeGradient(lg.gradWK, stepDiv)
            normalizeGradient(lg.gradWV, stepDiv)
            normalizeGradient(lg.gradAttentionNormScale, stepDiv)
            normalizeGradient(lg.gradFeedForwardNormScale, stepDiv)
            normalizeGradient(lg.gradLoraQa, stepDiv)
            normalizeGradient(lg.gradLoraQb, stepDiv)
            normalizeGradient(lg.gradLoraVa, stepDiv)
            normalizeGradient(lg.gradLoraVb, stepDiv)
        }

        if (gradientProbe != null) {
            val selectedGradient = when {
                gradientProbe.parameterName == "wHead" -> gradWHead
                gradientProbe.parameterName == "wEmbed" -> gradWEmbed
                gradientProbe.parameterName == "final_norm.scale" -> gradFinalNormScale
                gradientProbe.parameterName.startsWith("layers.") -> {
                    val parts = gradientProbe.parameterName.split(".", limit = 3)
                    val lIdx = parts[1].toIntOrNull() ?: 0
                    val subName = parts[2]
                    val lg = layerGrads[lIdx]
                    when (subName) {
                        "wDown", "feed_forward.down.weight" -> lg.gradWDown
                        "wUp", "feed_forward.up.weight" -> lg.gradWUp
                        "wGate", "feed_forward.gate.weight" -> lg.gradWGate
                        "wO", "attention.output.weight" -> lg.gradWO
                        "wQ", "attention.query.weight" -> lg.gradWQ
                        "wK", "attention.key.weight" -> lg.gradWK
                        "wV", "attention.value.weight" -> lg.gradWV
                        "normalization.attention.scale", "attentionNormScale" -> lg.gradAttentionNormScale
                        "normalization.feed_forward.scale", "feedForwardNormScale" -> lg.gradFeedForwardNormScale
                        "loraQa", "adapter.q.a" -> lg.gradLoraQa
                        "loraQb", "adapter.q.b" -> lg.gradLoraQb
                        "loraVa", "adapter.v.a" -> lg.gradLoraVa
                        "loraVb", "adapter.v.b" -> lg.gradLoraVb
                        else -> throw IllegalArgumentException("Unsupported gradient-check parameter: ${gradientProbe.parameterName}")
                    }
                }
                else -> {
                    val lg = layerGrads[0]
                    when (gradientProbe.parameterName) {
                        "wDown" -> lg.gradWDown
                        "wUp" -> lg.gradWUp
                        "wGate" -> lg.gradWGate
                        "wO" -> lg.gradWO
                        "wQ" -> lg.gradWQ
                        "wK" -> lg.gradWK
                        "wV" -> lg.gradWV
                        "normalization.attention.scale", "attentionNormScale" -> lg.gradAttentionNormScale
                        "normalization.feed_forward.scale", "feedForwardNormScale" -> lg.gradFeedForwardNormScale
                        "loraQa" -> lg.gradLoraQa
                        "loraQb" -> lg.gradLoraQb
                        "loraVa" -> lg.gradLoraVa
                        "loraVb" -> lg.gradLoraVb
                        else -> throw IllegalArgumentException("Unsupported gradient-check parameter: ${gradientProbe.parameterName}")
                    }
                }
            }
            val resolvedIndex = if (gradientProbe.parameterIndex == -1) {
                selectedGradient.indices.maxByOrNull {
                    kotlin.math.abs(selectedGradient[it])
                } ?: throw IllegalStateException("Cannot inspect an empty gradient tensor.")
            } else {
                gradientProbe.parameterIndex
            }
            require(resolvedIndex in selectedGradient.indices) {
                "Gradient index ${resolvedIndex} is outside ${gradientProbe.parameterName}."
            }
            gradientProbe.parameterIndex = resolvedIndex
            gradientProbe.analyticalGradient = selectedGradient[resolvedIndex]
        }

        if (!updateParameters) {
            return if (validSteps > 0) totalLoss / validSteps else Float.NaN
        }

        if (gradientAccumulator != null) {
            if (validSteps > 0) {
                val sampleGradients = ArrayList<FloatArray>(3 + layerGrads.size * 13)
                sampleGradients += gradWHead
                sampleGradients += gradWEmbed
                sampleGradients += gradFinalNormScale
                for (layerGradient in layerGrads) {
                    sampleGradients += layerGradient.gradWDown
                    sampleGradients += layerGradient.gradWUp
                    sampleGradients += layerGradient.gradWGate
                    sampleGradients += layerGradient.gradWO
                    sampleGradients += layerGradient.gradWQ
                    sampleGradients += layerGradient.gradWK
                    sampleGradients += layerGradient.gradWV
                    sampleGradients += layerGradient.gradLoraQa
                    sampleGradients += layerGradient.gradLoraQb
                    sampleGradients += layerGradient.gradLoraVa
                    sampleGradients += layerGradient.gradLoraVb
                    sampleGradients += layerGradient.gradAttentionNormScale
                    sampleGradients += layerGradient.gradFeedForwardNormScale
                }
                require(sampleGradients.size == gradientAccumulator.gradients.size) {
                    "Gradient accumulator tensor count does not match the active architecture."
                }
                for (tensorIndex in sampleGradients.indices) {
                    require(sampleGradients[tensorIndex].size <= gradientAccumulator.gradients[tensorIndex].size) {
                        "Sample gradient exceeds the resident model tensor."
                    }
                }

                // SFT accumulates token sums; GRPO averages each response sequence.
                val accumulationWeight = if (policyObjective != null) 1 else validSteps
                val residentAccumulator = gradientAccumulator.resident
                if (residentAccumulator != null &&
                    VulkanTrainingBackend.accumulateResidentGradients(
                        residentAccumulator,
                        sampleGradients.toTypedArray(),
                        accumulationWeight
                    )) {
                    gradientAccumulator.targetCount = Math.addExact(
                        gradientAccumulator.targetCount,
                        accumulationWeight
                    )
                    return totalLoss / validSteps
                }

                if (residentAccumulator != null) {
                    // Failed dispatches do not swap active/spare; recover the committed
                    // prefix before appending this sample with the CPU fallback.
                    if (!VulkanTrainingBackend.downloadResidentGradientAccumulator(
                            residentAccumulator,
                            gradientAccumulator.gradients
                        )) {
                        VulkanTrainingBackend.discardResidentGradientAccumulator(residentAccumulator)
                        gradientAccumulator.resident = null
                        throw IllegalStateException(
                            "Vulkan gradient accumulation failed and its committed sums could not be recovered."
                        )
                    }
                    gradientAccumulator.resident = null
                }

                for (tensorIndex in sampleGradients.indices) {
                    val source = sampleGradients[tensorIndex]
                    val destination = gradientAccumulator.gradients[tensorIndex]
                    for (elementIndex in source.indices) {
                        destination[elementIndex] += source[elementIndex] * accumulationWeight
                    }
                }
                gradientAccumulator.targetCount = Math.addExact(
                    gradientAccumulator.targetCount,
                    accumulationWeight
                )
            }
            return if (validSteps > 0) totalLoss / validSteps else Float.NaN
        }

        val beta1Pow = Math.pow(optimizerConfig.beta1.toDouble(), nextAdamStep.toDouble()).toFloat()
        val beta2Pow = Math.pow(optimizerConfig.beta2.toDouble(), nextAdamStep.toDouble()).toFloat()
        val biasCorr1 = 1f - beta1Pow
        val biasCorr2 = 1f - beta2Pow

        val parameterList = mutableListOf<Float16ParameterArray>()
        val gradientList = mutableListOf<FloatArray>()
        val firstMomentList = mutableListOf<FloatArray>()
        val secondMomentList = mutableListOf<FloatArray>()
        val weightDecayList = mutableListOf<Float>()

        parameterList.add(wHead); gradientList.add(gradWHead); firstMomentList.add(mHead); secondMomentList.add(vHead); weightDecayList.add(0f)
        parameterList.add(wEmbed); gradientList.add(gradWEmbed); firstMomentList.add(mEmbed); secondMomentList.add(vEmbed); weightDecayList.add(0f)
        parameterList.add(finalNormScale); gradientList.add(gradFinalNormScale); firstMomentList.add(mFinalNormScale); secondMomentList.add(vFinalNormScale); weightDecayList.add(0f)

        for (l in 0 until layerCount) {
            val b = blocks[l]
            val lg = layerGrads[l]

            parameterList.add(b.wDown); gradientList.add(lg.gradWDown); firstMomentList.add(b.mWDown); secondMomentList.add(b.vWDown); weightDecayList.add(optimizerConfig.weightDecay)
            parameterList.add(b.wUp); gradientList.add(lg.gradWUp); firstMomentList.add(b.mWUp); secondMomentList.add(b.vWUp); weightDecayList.add(optimizerConfig.weightDecay)
            parameterList.add(b.wGate); gradientList.add(lg.gradWGate); firstMomentList.add(b.mWGate); secondMomentList.add(b.vWGate); weightDecayList.add(optimizerConfig.weightDecay)
            parameterList.add(b.wO); gradientList.add(lg.gradWO); firstMomentList.add(b.mWO); secondMomentList.add(b.vWO); weightDecayList.add(optimizerConfig.weightDecay)
            parameterList.add(b.wQ); gradientList.add(lg.gradWQ); firstMomentList.add(b.mWQ); secondMomentList.add(b.vWQ); weightDecayList.add(optimizerConfig.weightDecay)
            parameterList.add(b.wK); gradientList.add(lg.gradWK); firstMomentList.add(b.mWK); secondMomentList.add(b.vWK); weightDecayList.add(optimizerConfig.weightDecay)
            parameterList.add(b.wV); gradientList.add(lg.gradWV); firstMomentList.add(b.mWV); secondMomentList.add(b.vWV); weightDecayList.add(optimizerConfig.weightDecay)

            parameterList.add(b.loraQa); gradientList.add(lg.gradLoraQa); firstMomentList.add(b.mLoraQa); secondMomentList.add(b.vLoraQa); weightDecayList.add(0f)
            parameterList.add(b.loraQb); gradientList.add(lg.gradLoraQb); firstMomentList.add(b.mLoraQb); secondMomentList.add(b.vLoraQb); weightDecayList.add(0f)
            parameterList.add(b.loraVa); gradientList.add(lg.gradLoraVa); firstMomentList.add(b.mLoraVa); secondMomentList.add(b.vLoraVa); weightDecayList.add(0f)
            parameterList.add(b.loraVb); gradientList.add(lg.gradLoraVb); firstMomentList.add(b.mLoraVb); secondMomentList.add(b.vLoraVb); weightDecayList.add(0f)
            parameterList.add(b.attentionNormScale); gradientList.add(lg.gradAttentionNormScale); firstMomentList.add(b.mAttentionNormScale); secondMomentList.add(b.vAttentionNormScale); weightDecayList.add(0f)
            parameterList.add(b.feedForwardNormScale); gradientList.add(lg.gradFeedForwardNormScale); firstMomentList.add(b.mFeedForwardNormScale); secondMomentList.add(b.vFeedForwardNormScale); weightDecayList.add(0f)
        }

        val gradientGroups = gradientList.toTypedArray()
        val clippedOnGpu =
            tryNormalizeAndClipGradientsOnVulkan(gradientGroups, optimizerConfig.maximumGradientNorm)
        val clipFactor = if (clippedOnGpu) {
            1.0f
        } else {
            var sumSquares = 0f
            for (gradient in gradientGroups) {
                sumSquares += computeSumSquares(gradient)
            }
            val totalNorm = sqrt(sumSquares)
            if (!totalNorm.isFinite()) {
                return Float.NaN
            }
            if (totalNorm > optimizerConfig.maximumGradientNorm) {
                optimizerConfig.maximumGradientNorm / (totalNorm + 1.0e-6f)
            } else {
                1.0f
            }
        }

        applyAdamWUpdate(
            parameters = parameterList.toTypedArray(),
            gradients = gradientGroups,
            firstMoments = firstMomentList.toTypedArray(),
            secondMoments = secondMomentList.toTypedArray(),
            weightDecayByGroup = weightDecayList.toFloatArray(),
            learningRate = lr,
            biasCorrection1 = biasCorr1,
            biasCorrection2 = biasCorr2,
            gradientClipFactor = clipFactor
        )
        if (advancesOptimizerStep) adamStep = nextAdamStep

        return if (validSteps > 0) totalLoss / validSteps else Float.NaN
    }

    private fun currentNamedParameterTensors(): List<VulkanModelParameterTensor> =
        buildList(3 + layerCount * 13) {
            add(VulkanModelParameterTensor("token.embedding.weight", wEmbed))
            add(VulkanModelParameterTensor("lm_head.weight", wHead))
            add(VulkanModelParameterTensor("final_norm.scale", finalNormScale))
            for ((layerIndex, block) in blocks.withIndex()) {
                val prefix = "layers.$layerIndex"
                add(VulkanModelParameterTensor("$prefix.attention.query.weight", block.wQ))
                add(VulkanModelParameterTensor("$prefix.attention.key.weight", block.wK))
                add(VulkanModelParameterTensor("$prefix.attention.value.weight", block.wV))
                add(VulkanModelParameterTensor("$prefix.attention.output.weight", block.wO))
                add(VulkanModelParameterTensor("$prefix.feed_forward.gate.weight", block.wGate))
                add(VulkanModelParameterTensor("$prefix.feed_forward.up.weight", block.wUp))
                add(VulkanModelParameterTensor("$prefix.feed_forward.down.weight", block.wDown))
                add(VulkanModelParameterTensor("$prefix.adapter.q.a", block.loraQa))
                add(VulkanModelParameterTensor("$prefix.adapter.q.b", block.loraQb))
                add(VulkanModelParameterTensor("$prefix.adapter.v.a", block.loraVa))
                add(VulkanModelParameterTensor("$prefix.adapter.v.b", block.loraVb))
                add(VulkanModelParameterTensor("$prefix.normalization.attention.scale", block.attentionNormScale))
                add(VulkanModelParameterTensor("$prefix.normalization.feed_forward.scale", block.feedForwardNormScale))
            }
        }

    private fun currentParameterArrays(): Array<Float16ParameterArray> {
        val arrays = ArrayList<Float16ParameterArray>(3 + layerCount * 13)
        arrays += wHead
        arrays += wEmbed
        arrays += finalNormScale
        for (block in blocks) {
            arrays += block.wDown
            arrays += block.wUp
            arrays += block.wGate
            arrays += block.wO
            arrays += block.wQ
            arrays += block.wK
            arrays += block.wV
            arrays += block.loraQa
            arrays += block.loraQb
            arrays += block.loraVa
            arrays += block.loraVb
            arrays += block.attentionNormScale
            arrays += block.feedForwardNormScale
        }
        return arrays.toTypedArray()
    }

    private fun currentFirstMomentArrays(): Array<FloatArray> {
        val arrays = ArrayList<FloatArray>(3 + layerCount * 13)
        arrays += mHead
        arrays += mEmbed
        arrays += mFinalNormScale
        for (block in blocks) {
            arrays += block.mWDown
            arrays += block.mWUp
            arrays += block.mWGate
            arrays += block.mWO
            arrays += block.mWQ
            arrays += block.mWK
            arrays += block.mWV
            arrays += block.mLoraQa
            arrays += block.mLoraQb
            arrays += block.mLoraVa
            arrays += block.mLoraVb
            arrays += block.mAttentionNormScale
            arrays += block.mFeedForwardNormScale
        }
        return arrays.toTypedArray()
    }

    private fun currentSecondMomentArrays(): Array<FloatArray> {
        val arrays = ArrayList<FloatArray>(3 + layerCount * 13)
        arrays += vHead
        arrays += vEmbed
        arrays += vFinalNormScale
        for (block in blocks) {
            arrays += block.vWDown
            arrays += block.vWUp
            arrays += block.vWGate
            arrays += block.vWO
            arrays += block.vWQ
            arrays += block.vWK
            arrays += block.vWV
            arrays += block.vLoraQa
            arrays += block.vLoraQb
            arrays += block.vLoraVa
            arrays += block.vLoraVb
            arrays += block.vAttentionNormScale
            arrays += block.vFeedForwardNormScale
        }
        return arrays.toTypedArray()
    }

    private fun tryNormalizeAndClipGradientsOnVulkan(
        gradients: Array<FloatArray>,
        maximumGradientNorm: Float
    ): Boolean {
        if (!VulkanTrainingBackend.isResidentGradientAccumulatorAvailable) return false
        val accumulator = VulkanTrainingBackend.createResidentGradientAccumulator(gradients)
            ?: return false
        try {
            if (!VulkanTrainingBackend.accumulateResidentGradients(
                    accumulator,
                    gradients,
                    targetWeight = 1
                )) {
                return false
            }
            if (VulkanTrainingBackend.finalizeResidentGradientAccumulator(
                    accumulator,
                    gradients,
                    targetCount = 1,
                    maximumGradientNorm = maximumGradientNorm
                )) {
                return true
            }
            if (!VulkanTrainingBackend.downloadResidentGradientAccumulator(
                    accumulator,
                    gradients
                )) {
                throw IllegalStateException(
                    "Vulkan gradient clipping failed and its original gradients could not be recovered."
                )
            }
            return false
        } finally {
            if (!accumulator.released) {
                VulkanTrainingBackend.discardResidentGradientAccumulator(accumulator)
            }
        }
    }

    private fun createBatchGradientAccumulator(): BatchGradientAccumulator {
        val parameters = currentParameterArrays()
        val gradients = Array(parameters.size) { index ->
            FloatArray(parameters[index].size)
        }
        val resident = if (VulkanTrainingBackend.isResidentGradientAccumulatorAvailable) {
            VulkanTrainingBackend.createResidentGradientAccumulator(gradients)
        } else {
            null
        }
        return BatchGradientAccumulator(
            gradients = gradients,
            resident = resident
        )
    }

    /** Applies one target-weighted AdamW update after every micro-batch sample is processed. */
    private fun applyAccumulatedGradients(accumulator: BatchGradientAccumulator) {
        require(accumulator.targetCount > 0) {
            "Cannot apply an empty gradient accumulation batch."
        }

        val parameters = currentParameterArrays()
        val gradients = accumulator.gradients
        val firstMoments = currentFirstMomentArrays()
        val secondMoments = currentSecondMomentArrays()
        require(
            parameters.size == gradients.size &&
                parameters.size == firstMoments.size &&
                parameters.size == secondMoments.size
        ) { "Optimizer tensor groups do not match the active architecture." }

        for (index in gradients.indices) {
            require(
                gradients[index].size <= parameters[index].size &&
                    parameters[index].size == firstMoments[index].size &&
                    parameters[index].size == secondMoments[index].size
            ) { "Optimizer tensor shape mismatch at index $index." }
        }

        var clippedOnGpu = false
        val residentAccumulator = accumulator.resident
        var residentGradient: VulkanTensorAllocation? = null
        if (residentAccumulator != null) {
            clippedOnGpu = VulkanTrainingBackend.finalizeResidentGradientAccumulator(
                accumulator = residentAccumulator,
                destinationTensors = gradients,
                targetCount = accumulator.targetCount,
                maximumGradientNorm = optimizerConfig.maximumGradientNorm,
                retainResidentBuffer = true
            )
            if (clippedOnGpu) {
                // The finalizer swaps the normalized/clipped result into the active
                // allocation; keep it alive so AdamW can consume it without re-upload.
                residentGradient = residentAccumulator.active
            } else if (!VulkanTrainingBackend.downloadResidentGradientAccumulator(
                    residentAccumulator,
                    gradients
                )) {
                VulkanTrainingBackend.discardResidentGradientAccumulator(residentAccumulator)
                accumulator.resident = null
                throw IllegalStateException(
                    "Vulkan gradient norm/clipping failed and its committed sums could not be recovered."
                )
            }
            accumulator.resident = null
        }

        try {
            var sumSquares = 0f
            if (!clippedOnGpu) {
                for (gradient in gradients) {
                    normalizeGradient(gradient, accumulator.targetCount.toFloat())
                    sumSquares += computeSumSquares(gradient)
                }
            }

            val totalNorm = if (clippedOnGpu) 0.0f else sqrt(sumSquares)
            if (!clippedOnGpu && !totalNorm.isFinite()) {
                throw IllegalStateException("Accumulated gradient norm is not finite.")
            }
            val clipFactor = if (clippedOnGpu) {
                1.0f
            } else if (totalNorm > optimizerConfig.maximumGradientNorm) {
                optimizerConfig.maximumGradientNorm / (totalNorm + 1.0e-6f)
            } else {
                1.0f
            }

            val nextAdamStep = Math.addExact(adamStep, 1)
            val learningRate = optimizerConfig.baseLearningRate / (1f + optimizerConfig.learningRateDecay * nextAdamStep)
            val biasCorrection1 = 1f -
                Math.pow(optimizerConfig.beta1.toDouble(), nextAdamStep.toDouble()).toFloat()
            val biasCorrection2 = 1f -
                Math.pow(optimizerConfig.beta2.toDouble(), nextAdamStep.toDouble()).toFloat()
            val weightDecayByGroup = FloatArray(parameters.size).also { values ->
                for (layer in 0 until layerCount) {
                    val offset = 3 + layer * 13
                    for (index in 0 until 7) values[offset + index] = optimizerConfig.weightDecay
                }
            }

            applyAdamWUpdate(
                parameters = parameters,
                gradients = gradients,
                firstMoments = firstMoments,
                secondMoments = secondMoments,
                weightDecayByGroup = weightDecayByGroup,
                learningRate = learningRate,
                biasCorrection1 = biasCorrection1,
                biasCorrection2 = biasCorrection2,
                gradientClipFactor = clipFactor,
                residentGradient = residentGradient
            )
            adamStep = nextAdamStep
        } finally {
            residentAccumulator?.let { value ->
                VulkanTrainingBackend.discardResidentGradientAccumulator(value)
            }
        }
    }

    /**
     * Executes one logical AdamW update. The preferred Vulkan path updates resident
     * FP16 weights and FP32 moments in place; staged Vulkan and Kotlin remain fallbacks.
     */
    private fun applyAdamWUpdate(
        parameters: Array<Float16ParameterArray>,
        gradients: Array<FloatArray>,
        firstMoments: Array<FloatArray>,
        secondMoments: Array<FloatArray>,
        weightDecayByGroup: FloatArray,
        learningRate: Float,
        biasCorrection1: Float,
        biasCorrection2: Float,
        gradientClipFactor: Float,
        residentGradient: VulkanTensorAllocation? = null
    ) {
        applyAdamWUpdateTransaction(
            parameters = parameters,
            gradients = gradients,
            firstMoments = firstMoments,
            secondMoments = secondMoments,
            weightDecayByGroup = weightDecayByGroup,
            learningRate = learningRate,
            biasCorrection1 = biasCorrection1,
            biasCorrection2 = biasCorrection2,
            gradientClipFactor = gradientClipFactor,
            residentGradient = residentGradient
        )
    }

    private fun applyAdamWUpdateTransaction(
        parameters: Array<Float16ParameterArray>,
        gradients: Array<FloatArray>,
        firstMoments: Array<FloatArray>,
        secondMoments: Array<FloatArray>,
        weightDecayByGroup: FloatArray,
        learningRate: Float,
        biasCorrection1: Float,
        biasCorrection2: Float,
        gradientClipFactor: Float,
        residentGradient: VulkanTensorAllocation? = null
    ) {
        require(parameters.isNotEmpty()) {
            "AdamW requires at least one parameter group."
        }
        require(
            parameters.size == gradients.size &&
                parameters.size == firstMoments.size &&
                parameters.size == secondMoments.size &&
                parameters.size == weightDecayByGroup.size
        ) {
            "AdamW tensor and weight-decay group counts must match."
        }

        val optimizerOperationCount = gradients.sumOf { gradient -> gradient.size.toLong() }
        val gpuDispatchStartNanos = System.nanoTime()
        val gpuOrStagedUpdateCompleted = VulkanTrainingBackend.tryApplyFp16AdamWUpdate(
                parameters = parameters,
                gradients = gradients,
                firstMoments = firstMoments,
                secondMoments = secondMoments,
                weightDecayByGroup = weightDecayByGroup,
                learningRate = learningRate,
                beta1 = optimizerConfig.beta1,
                beta2 = optimizerConfig.beta2,
                biasCorrection1 = biasCorrection1,
                biasCorrection2 = biasCorrection2,
                epsilon = optimizerConfig.epsilon,
                gradientClipFactor = gradientClipFactor,
                residentGradient = residentGradient
            )
        if (gpuOrStagedUpdateCompleted) {
            runCatching {
                synchronizeVulkanModelTensorResidency("Vulkan AdamW parameter update")
            }.onFailure { error ->
                ArgusDiagnosticBridge.warning(TAG,
                    "AdamW committed successfully, but model-residency telemetry/reconciliation needs retry.",
                    error
                )
            }
            VulkanTrainingBackend.recordGpuAdamWTiming(
                optimizerOperationCount,
                System.nanoTime() - gpuDispatchStartNanos
            )
            return
        }

        // Compare complete CPU commit cost against the complete GPU transaction.
        // The timer starts after a rejected Vulkan attempt so CPU calibration does not
        // inherit failed-GPU dispatch overhead.
        val cpuOperationCount = optimizerOperationCount
        val cpuDispatchStartNanos = System.nanoTime()

        // Validate every CPU update before mutating any authoritative model or
        // optimizer tensor. This keeps the fallback transactional without allocating
        // a second full copy of the model, first moments, or second moments.
        for (groupIndex in parameters.indices) {
            val parameter = parameters[groupIndex]
            val gradient = gradients[groupIndex]
            val firstMoment = firstMoments[groupIndex]
            val secondMoment = secondMoments[groupIndex]
            require(
                gradient.size <= parameter.size &&
                    parameter.size == firstMoment.size &&
                    parameter.size == secondMoment.size
            ) {
                "AdamW tensor shape mismatch at parameter group $groupIndex."
            }
            val weightDecayValue = weightDecayByGroup[groupIndex]
            require(weightDecayValue.isFinite() && weightDecayValue >= 0f) {
                "AdamW weight decay must be finite and non-negative."
            }
            for (elementIndex in gradient.indices) {
                val clippedGradient = gradient[elementIndex] * gradientClipFactor
                val oldParameter = parameter[elementIndex]
                val oldFirstMoment = firstMoment[elementIndex]
                val oldSecondMoment = secondMoment[elementIndex]
                require(
                    clippedGradient.isFinite() &&
                        oldParameter.isFinite() &&
                        oldFirstMoment.isFinite() &&
                        oldSecondMoment.isFinite() &&
                        oldSecondMoment >= 0f
                ) {
                    "AdamW CPU fallback input contains a non-finite or invalid value at group $groupIndex, index $elementIndex."
                }

                val nextFirstMoment =
                    optimizerConfig.beta1 * oldFirstMoment + (1f - optimizerConfig.beta1) * clippedGradient
                val nextSecondMoment =
                    optimizerConfig.beta2 * oldSecondMoment +
                        (1f - optimizerConfig.beta2) * clippedGradient * clippedGradient
                require(
                    nextFirstMoment.isFinite() &&
                        nextSecondMoment.isFinite() &&
                        nextSecondMoment >= 0f
                ) {
                    "AdamW CPU fallback produced invalid moments at group $groupIndex, index $elementIndex."
                }
                val correctedFirstMoment = nextFirstMoment / biasCorrection1
                val correctedSecondMoment = nextSecondMoment / biasCorrection2
                val update =
                    correctedFirstMoment / (sqrt(correctedSecondMoment) + optimizerConfig.epsilon) +
                        weightDecayValue * oldParameter
                Float16Codec.fromFiniteFloat(oldParameter - learningRate * update)
            }
        }

        // Commit only after every parameter group has passed numerical validation.
        for (index in parameters.indices) {
            applyClip(gradients[index], gradientClipFactor)
            adamUpdate(
                param = parameters[index],
                grad = gradients[index],
                m = firstMoments[index],
                v = secondMoments[index],
                lr = learningRate,
                biasCorr1 = biasCorrection1,
                biasCorr2 = biasCorrection2,
                wd = weightDecayByGroup[index]
            )
        }
        runCatching {
            synchronizeVulkanModelTensorResidency("Kotlin AdamW fallback parameter update")
        }.onFailure { error ->
            ArgusDiagnosticBridge.warning(TAG,
                "CPU AdamW committed successfully, but Vulkan model-residency reconciliation needs retry.",
                error
            )
        }
        VulkanTrainingBackend.recordCpuAdamWTiming(
            cpuOperationCount,
            System.nanoTime() - cpuDispatchStartNanos
        )
    }

    private fun normalizeGradient(grad: FloatArray, div: Float) {
        val inv = 1.0f / div
        for (i in grad.indices) grad[i] *= inv
    }

    private fun computeSumSquares(arr: FloatArray): Float {
        var s = 0f
        for (i in arr.indices) s += arr[i] * arr[i]
        return s
    }

    private fun applyClip(arr: FloatArray, factor: Float) {
        if (factor == 1.0f) return
        for (i in arr.indices) arr[i] *= factor
    }

    private fun adamUpdate(
        param: Float16ParameterArray,
        grad: FloatArray,
        m: FloatArray,
        v: FloatArray,
        lr: Float,
        biasCorr1: Float,
        biasCorr2: Float,
        wd: Float = 0f
    ) {
        require(param.size == m.size && param.size == v.size) {
            "FP16 parameters and FP32 AdamW moments must have matching tensor sizes."
        }
        val limit = min(param.size, grad.size)
        for (index in 0 until limit) {
            val gradient = grad[index]
            val parameter = param[index]
            m[index] = optimizerConfig.beta1 * m[index] + (1f - optimizerConfig.beta1) * gradient
            v[index] = optimizerConfig.beta2 * v[index] + (1f - optimizerConfig.beta2) * gradient * gradient
            val correctedFirstMoment = m[index] / biasCorr1
            val correctedSecondMoment = v[index] / biasCorr2
            val update = correctedFirstMoment / (sqrt(correctedSecondMoment) + optimizerConfig.epsilon) +
                wd * parameter
            val updatedParameter = parameter - lr * update
            require(updatedParameter.isFinite()) {
                "FP16 AdamW produced a non-finite parameter update."
            }
            param[index] = updatedParameter
        }
    }

    private fun adamUpdate(
        param: FloatArray,
        grad: FloatArray,
        m: FloatArray,
        v: FloatArray,
        lr: Float,
        biasCorr1: Float,
        biasCorr2: Float,
        wd: Float = 0f
    ) {
        val limit = min(param.size, grad.size)
        for (i in 0 until limit) {
            val g = grad[i]
            m[i] = optimizerConfig.beta1 * m[i] + (1f - optimizerConfig.beta1) * g
            v[i] = optimizerConfig.beta2 * v[i] + (1f - optimizerConfig.beta2) * g * g
            val mHat = m[i] / biasCorr1
            val vHat = v[i] / biasCorr2
            param[i] -= lr * (mHat / (sqrt(vHat) + optimizerConfig.epsilon) + wd * param[i])
        }
    }

    /**
     * Writes the scaled token embedding for [tokenId]. No position signal is
     * added here: rotary embeddings carry position exclusively through the
     * rotation of attention queries and keys.
     */
    private fun computeTokenEmbedding(tokenId: Int, scale: Float, out: FloatArray) {
        val embOffset = if (tokenId in 0 until vocabCap) tokenId * dModel else 0
        for (d in 0 until dModel) out[d] = wEmbed[embOffset + d] * scale
    }

    private fun computeLinear(
        x: FloatArray,
        weights: Float16ParameterArray,
        inputColumns: Int,
        outputColumns: Int,
        output: FloatArray
    ) {
        require(weights.size == Math.multiplyExact(inputColumns, outputColumns)) {
            "FP16 linear matrix shape does not match its storage."
        }
        for (column in 0 until outputColumns) {
            var sum = 0f
            for (row in 0 until inputColumns) {
                sum += x[row] * weights[row * outputColumns + column]
            }
            output[column] = sum
        }
    }

    private fun computeLinear(x: FloatArray, w: FloatArray, inDim: Int, outDim: Int, out: FloatArray) {
        for (c in 0 until outDim) {
            var sum = 0f
            for (r in 0 until inDim) sum += x[r] * w[r * outDim + c]
            out[c] = sum
        }
    }

    private fun flattenRows(rows: Array<FloatArray>): FloatArray {
        if (rows.isEmpty()) return FloatArray(0)
        val columnCount = rows[0].size
        require(rows.all { row -> row.size == columnCount }) {
            "Matrix rows must have a consistent width."
        }
        val elementCount = Math.multiplyExact(rows.size, columnCount)
        return FloatArray(elementCount).also { flattened ->
            for (rowIndex in rows.indices) {
                System.arraycopy(
                    rows[rowIndex],
                    0,
                    flattened,
                    rowIndex * columnCount,
                    columnCount
                )
            }
        }
    }

    private fun transposeRows(rows: Array<FloatArray>): Array<FloatArray> {
        if (rows.isEmpty()) return emptyArray()
        val columnCount = rows[0].size
        require(rows.all { row -> row.size == columnCount }) {
            "Matrix rows must have a consistent width."
        }
        return Array(columnCount) { column ->
            FloatArray(rows.size) { row -> rows[row][column] }
        }
    }

    private fun computeLinearBatch(
        inputs: Array<FloatArray>,
        weights: Float16ParameterArray,
        inputColumns: Int,
        outputColumns: Int,
        outputs: Array<FloatArray>,
        transposeWeights: Boolean = false
    ) {
        val fp16Dispatched = VulkanTrainingBackend.tryApplyFp16Linear(
            inputRows = inputs,
            weights = weights,
            outputRows = outputs,
            inputColumns = inputColumns,
            outputColumns = outputColumns,
            transposeWeights = transposeWeights
        )
        if (fp16Dispatched) return
        check(VulkanTrainingBackend.synchronizeModelParameterTensor(weights)) {
            "GPU-resident linear weights could not be recovered before CPU fallback."
        }

        computeLinearBatch(
            inputs = inputs,
            weights = weights.toFloatArray(),
            inputColumns = inputColumns,
            outputColumns = outputColumns,
            outputs = outputs,
            transposeWeights = transposeWeights
        )
    }

    private fun computeLinearBatch(
        inputs: Array<FloatArray>,
        weights: FloatArray,
        inputColumns: Int,
        outputColumns: Int,
        outputs: Array<FloatArray>,
        transposeWeights: Boolean = false
    ) {
        val dispatchedToVulkan = VulkanTrainingBackend.tryApplyLinear(
            inputRows = inputs,
            weights = weights,
            outputRows = outputs,
            inputColumns = inputColumns,
            outputColumns = outputColumns,
            transposeWeights = transposeWeights
        )
        if (dispatchedToVulkan) return

        val operationCount = runCatching {
            Math.multiplyExact(
                Math.multiplyExact(inputs.size.toLong(), inputColumns.toLong()),
                outputColumns.toLong()
            )
        }.getOrNull()
        val cpuStartNanos = System.nanoTime()
        if (transposeWeights) {
            for (row in inputs.indices) {
                computeLinearTransposed(
                    inputs[row],
                    weights,
                    inputColumns,
                    outputColumns,
                    outputs[row]
                )
            }
        } else {
            for (row in inputs.indices) {
                computeLinear(
                    inputs[row],
                    weights,
                    inputColumns,
                    outputColumns,
                    outputs[row]
                )
            }
        }
        if (operationCount != null) {
            VulkanTrainingBackend.recordCpuLinearTiming(
                operationCount,
                System.nanoTime() - cpuStartNanos
            )
        }
    }

    private fun computeBatchedLinear(
        inputs: Array<Array<FloatArray>>,
        weights: Array<Float16ParameterArray>,
        outputs: Array<Array<FloatArray>>,
        inputColumns: Int,
        outputColumns: Int,
        transposeWeights: Boolean = false
    ) {
        val sharedInput = inputs.firstOrNull()
        val residentDispatched = sharedInput != null &&
            inputs.all { batchInput -> batchInput === sharedInput } &&
            VulkanTrainingBackend.tryApplyResidentProjectionSet(
                inputRows = sharedInput,
                weightTensors = weights,
                outputRows = outputs,
                inputColumns = inputColumns,
                outputColumns = outputColumns,
                transposeWeights = transposeWeights
            )
        if (residentDispatched) return

        val fp16Dispatched = VulkanTrainingBackend.tryApplyFp16BatchedLinear(
            inputBatches = inputs,
            weightBatches = weights,
            outputBatches = outputs,
            inputColumns = inputColumns,
            outputColumns = outputColumns,
            transposeWeights = transposeWeights
        )
        if (fp16Dispatched) return
        check(VulkanTrainingBackend.synchronizeModelParameterTensors(weights.toList())) {
            "GPU-resident batched weights could not be recovered before CPU fallback."
        }

        val fp32Weights = Array(weights.size) { index -> weights[index].toFloatArray() }
        computeBatchedLinear(
            inputs = inputs,
            weights = fp32Weights,
            outputs = outputs,
            inputColumns = inputColumns,
            outputColumns = outputColumns,
            transposeWeights = transposeWeights
        )
    }

    private fun computeBatchedLinear(
        inputs: Array<Array<FloatArray>>,
        weights: Array<FloatArray>,
        outputs: Array<Array<FloatArray>>,
        inputColumns: Int,
        outputColumns: Int,
        transposeWeights: Boolean = false
    ) {
        require(inputs.isNotEmpty()) { "Batched linear inputs must not be empty." }
        require(inputs.size == weights.size && inputs.size == outputs.size) {
            "Batched linear inputs, weights, and outputs must have matching batch counts."
        }

        val dispatchedToVulkan = VulkanTrainingBackend.tryApplyBatchedLinear(
            inputBatches = inputs,
            weightBatches = weights,
            outputBatches = outputs,
            inputColumns = inputColumns,
            outputColumns = outputColumns,
            transposeWeights = transposeWeights
        )
        if (dispatchedToVulkan) return

        val operationCount = runCatching {
            Math.multiplyExact(
                Math.multiplyExact(
                    Math.multiplyExact(inputs.size.toLong(), inputs[0].size.toLong()),
                    inputColumns.toLong()
                ),
                outputColumns.toLong()
            )
        }.getOrNull()
        val cpuStartNanos = System.nanoTime()
        for (batch in inputs.indices) {
            val weight = weights[batch]
            require(inputs[batch].size == outputs[batch].size) {
                "Batched linear input and output row counts must match."
            }
            for (row in inputs[batch].indices) {
                if (transposeWeights) {
                    computeLinearTransposed(
                        inputs[batch][row],
                        weight,
                        inputColumns,
                        outputColumns,
                        outputs[batch][row]
                    )
                } else {
                    computeLinear(
                        inputs[batch][row],
                        weight,
                        inputColumns,
                        outputColumns,
                        outputs[batch][row]
                    )
                }
            }
        }
        if (operationCount != null) {
            VulkanTrainingBackend.recordCpuLinearTiming(
                operationCount,
                System.nanoTime() - cpuStartNanos
            )
        }
    }

    private fun computeLinearTransposed(
        input: FloatArray,
        weights: Float16ParameterArray,
        inputColumns: Int,
        outputColumns: Int,
        output: FloatArray
    ) {
        require(weights.size == Math.multiplyExact(inputColumns, outputColumns)) {
            "FP16 transposed matrix shape does not match its storage."
        }
        for (column in 0 until outputColumns) {
            var sum = 0f
            val weightOffset = column * inputColumns
            for (inner in 0 until inputColumns) {
                sum += input[inner] * weights[weightOffset + inner]
            }
            output[column] = sum
        }
    }

    private fun computeLinearTransposed(
        input: FloatArray,
        weights: FloatArray,
        inputColumns: Int,
        outputColumns: Int,
        output: FloatArray
    ) {
        for (column in 0 until outputColumns) {
            var sum = 0f
            val weightOffset = column * inputColumns
            for (inner in 0 until inputColumns) {
                sum += input[inner] * weights[weightOffset + inner]
            }
            output[column] = sum
        }
    }

    private fun computeLinearWithLora(
        x: FloatArray, wBase: Float16ParameterArray,
        loraA: Float16ParameterArray, loraB: Float16ParameterArray,
        inDim: Int, outDim: Int, rank: Int,
        midBuf: FloatArray, finalOut: FloatArray
    ) {
        computeLinear(x, wBase, inDim, outDim, finalOut)
        addLoraProjection(x, loraA, loraB, inDim, outDim, rank, midBuf, finalOut)
    }

    private fun addLoraProjection(
        input: FloatArray,
        loraA: Float16ParameterArray,
        loraB: Float16ParameterArray,
        inputColumns: Int,
        outputColumns: Int,
        rank: Int,
        intermediate: FloatArray,
        output: FloatArray
    ) {
        for (rankIndex in 0 until rank) {
            var sum = 0f
            for (inputIndex in 0 until inputColumns) {
                sum += input[inputIndex] * loraA[inputIndex * rank + rankIndex]
            }
            intermediate[rankIndex] = sum
        }
        for (outputIndex in 0 until outputColumns) {
            var sum = 0f
            for (rankIndex in 0 until rank) {
                sum += intermediate[rankIndex] * loraB[rankIndex * outputColumns + outputIndex]
            }
            output[outputIndex] += sum
        }
    }

    private data class SampledToken(val tokenId: Int, val logProbability: Float)

    private fun sampleLogitsWithLogProbability(
        logits: FloatArray,
        vocabSize: Int,
        temperature: Float
    ): SampledToken {
        require(vocabSize > 0 && vocabSize <= logits.size)
        val temp = temperature.coerceAtLeast(0.1f)
        var maximum = -Float.MAX_VALUE
        for (index in 0 until vocabSize) maximum = max(maximum, logits[index] / temp)
        val exponentials = FloatArray(vocabSize)
        var denominator = 0f
        for (index in 0 until vocabSize) {
            val value = exp(((logits[index] / temp) - maximum).coerceIn(-50f, 50f))
            exponentials[index] = value
            denominator += value
        }
        if (!denominator.isFinite() || denominator <= 0f) {
            return SampledToken(Tokenizer.EOS_ID, 0f)
        }
        val draw = Random.nextFloat() * denominator
        var cumulative = 0f
        var selected = vocabSize - 1
        for (index in 0 until vocabSize) {
            cumulative += exponentials[index]
            if (cumulative >= draw) {
                selected = index
                break
            }
        }
        val logProbability = (logits[selected] / temp - maximum) - ln(denominator)
        return SampledToken(selected, logProbability)
    }

    private fun sampleLogits(logits: FloatArray, vocabSize: Int, temperature: Float): Int {
        val temp = max(temperature, 0.1f)
        var maxVal = -Float.MAX_VALUE
        for (i in 0 until vocabSize) {
            val scaled = logits[i] / temp
            if (scaled > maxVal) maxVal = scaled
        }
        var sumExp = 0f
        val expScores = FloatArray(vocabSize)
        for (i in 0 until vocabSize) {
            val e = exp(min(max(logits[i] / temp - maxVal, -50f), 50f))
            expScores[i] = e; sumExp += e
        }
        if (sumExp <= 0f || sumExp.isNaN()) return Tokenizer.EOS_ID
        val rand = Random.nextFloat() * sumExp
        var cum = 0f
        for (i in 0 until vocabSize) {
            cum += expScores[i]
            if (cum >= rand) return i
        }
        return vocabSize - 1
    }

    // =====================================================================
    // Benchmark
    // =====================================================================
    suspend fun runBenchmark(iterations: Int = 1): BenchmarkResult = withContext(Dispatchers.Default) {
        val startNs = System.nanoTime()
        generate("A.R.G.U.S benchmark probe", maxNewTokens = 20, temperature = 0.5f)
        val elapsedNs = System.nanoTime() - startNs
        val elapsedMs = elapsedNs / 1_000_000L
        val seconds = elapsedNs / 1_000_000_000.0f
        val tokens = 20
        val tps = if (seconds > 0) tokens / seconds else 0f
        val msPerToken = if (tokens > 0) elapsedMs.toFloat() / tokens else 0f
        val memMb = (countTrainableParameters() * Short.SIZE_BYTES.toLong()) / (1024f * 1024f)
        BenchmarkResult(tps, msPerToken, memMb, tokens, elapsedMs)
    }

    // =====================================================================
    // Checkpoint (ARG6 streaming writer; ARG5/ARG6 readers)
    // =====================================================================
    fun saveCheckpoint(): Boolean = synchronized(checkpointSaveLock) {
        try {
            val tokenizerArtifact = synchronized(modelLock) {
                check(!checkpointRestoreBlocked) {
                    "An existing checkpoint could not be restored; refusing to overwrite it without explicit recovery."
                }
                check(computeBackend.synchronizeAuthoritativeState()) {
                    "Model or optimizer state could not be recovered before checkpoint serialization."
                }
                writeArg6Checkpoint()
                // Avoid serializing and rewriting tokenizer.json for every optimizer
                // checkpoint when the tokenizer generation has not changed.
                val fingerprint = tokenizer.snapshotFingerprint()
                val artifactFile = File(context.filesDir, "tokenizer.json")
                if (
                    artifactFile.isFile &&
                    persistedTokenizerArtifactFingerprint == fingerprint
                ) {
                    null
                } else {
                    tokenizer.exportTokenizerJson() to fingerprint
                }
            }
            val file = File(context.filesDir, "argus_model_weights.bin")
            checkpointStateVerified = false
            val verified = verifyArg6CheckpointFile(file)
            synchronized(modelLock) {
                checkpointStateVerified = verified
                if (verified) {
                    activeCheckpointFormat = ModelCheckpointFormat.ARG6
                    checkpointOptimizerConfigurationFingerprint = optimizerConfig.fingerprint
                }
            }
            if (!verified) {
                checkpointRestoreBlocked = true
                ArgusDiagnosticBridge.error(TAG, "ARG6 checkpoint read-back verification failed.")
            } else {
                try {
                    if (tokenizerArtifact != null) {
                        persistTokenizerJsonArtifact(
                            serialized = tokenizerArtifact.first,
                            fingerprint = tokenizerArtifact.second
                        )
                    }
                } catch (artifactError: Exception) {
                    // ARG6 remains self-contained and verified. The JSON sidecar can
                    // be regenerated from the checkpoint on the next successful save/load.
                    ArgusDiagnosticBridge.warning(
                        TAG,
                        "The tokenizer.json sidecar could not be synchronized with ARG6.",
                        artifactError
                    )
                }
            }
            verified
        } catch (t: Throwable) {
            val rootCause = generateSequence(t) { error -> error.cause }
                .take(4)
                .last()
            val rootDetail = rootCause.message
                ?.lineSequence()
                ?.firstOrNull()
                ?.take(180)
            val diagnostic = buildString {
                append("Checkpoint save failed (")
                append(t.javaClass.simpleName)
                append("; root=")
                append(rootCause.javaClass.simpleName)
                append(')')
                if (!rootDetail.isNullOrBlank()) {
                    append(": ")
                    append(rootDetail)
                }
            }
            ArgusDiagnosticBridge.error(TAG, diagnostic, t)
            false
        }
    }


    /**
     * Atomically mirrors the checkpoint's tokenizer generation to a standalone
     * tokenizer.json artifact. The ARG6 checkpoint remains authoritative.
     */
    private fun persistTokenizerJsonArtifact(serialized: String, fingerprint: String) {
        val target = File(context.filesDir, "tokenizer.json")
        val temporary = File(context.filesDir, "tokenizer.json.tmp")
        try {
            FileOutputStream(temporary).use { output ->
                output.write(serialized.toByteArray(Charsets.UTF_8))
                output.fd.sync()
            }
            Files.move(
                temporary.toPath(),
                target.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE
            )
            persistedTokenizerArtifactFingerprint = fingerprint
        } catch (error: Throwable) {
            temporary.delete()
            throw error
        }
    }

    /**
     * Independently re-reads the committed ARG6 file and verifies its declared length,
     * optimizer configuration identity, and payload CRC32 before checkpoint-ready state
     * is published. The payload is streamed through a bounded buffer.
     */
    private fun verifyArg6CheckpointFile(file: File): Boolean {
        return try {
            require(file.isFile && file.length() >= ARG5_HEADER_SIZE.toLong()) {
                "ARG6 checkpoint is missing or shorter than its fixed header."
            }

            val headerBytes = FileInputStream(file).use { input ->
                input.readFully(ARG5_HEADER_SIZE)
            }
            val header = ByteBuffer.wrap(headerBytes).order(ByteOrder.LITTLE_ENDIAN)
            require(
                header.get() == MAGIC_0 && header.get() == MAGIC_1 &&
                    header.get() == MAGIC_2 && header.get() == MAGIC_6
            ) {
                "ARG6 checkpoint read-back magic is invalid."
            }
            require(header.int == ARG6_CHECKPOINT_VERSION) {
                "ARG6 checkpoint read-back version is unsupported."
            }
            require(header.int == ARG5_HEADER_SIZE) {
                "ARG6 checkpoint read-back header size is invalid."
            }
            val architectureIdLength = header.getInt(16)
            require(architectureIdLength in 1..512) {
                "ARG6 checkpoint architecture ID length is invalid."
            }

            header.position(ARG5_HEADER_SIZE - 16)
            val payloadByteCount = header.long
            val expectedChecksum = header.int.toLong() and 0xFFFF_FFFFL
            val flags = header.int
            val minimumPayloadBytes = Math.addExact(
                architectureIdLength.toLong(),
                TOKENIZER_FINGERPRINT_BYTES.toLong() * 2L
            )
            require(payloadByteCount >= minimumPayloadBytes) {
                "ARG6 checkpoint payload length is invalid."
            }
            require(flags == ARG6_OPTIMIZER_FINGERPRINT_FLAG) {
                "ARG6 checkpoint read-back contains unsupported flags."
            }

            val expectedFileLength = Math.addExact(
                ARG5_HEADER_SIZE.toLong(),
                payloadByteCount
            )
            require(file.length() == expectedFileLength) {
                "ARG6 checkpoint read-back length does not match the committed payload."
            }

            val actualChecksum = CRC32()
            BufferedInputStream(FileInputStream(file)).use { input ->
                skipFully(input, ARG5_HEADER_SIZE.toLong())
                val buffer = ByteArray(TENSOR_WRITE_BUFFER_BYTES)
                var remaining = payloadByteCount
                while (remaining > 0L) {
                    val requested = min(remaining, buffer.size.toLong()).toInt()
                    val count = input.read(buffer, 0, requested)
                    require(count > 0) {
                        "ARG6 checkpoint read-back payload ended unexpectedly."
                    }
                    actualChecksum.update(buffer, 0, count)
                    remaining -= count.toLong()
                }
                require(input.read() == -1) {
                    "ARG6 checkpoint read-back contains trailing bytes."
                }
            }
            require(actualChecksum.value == expectedChecksum) {
                "ARG6 checkpoint read-back checksum does not match."
            }

            val persistedOptimizerFingerprint = BufferedInputStream(FileInputStream(file)).use { input ->
                skipFully(
                    input,
                    ARG5_HEADER_SIZE.toLong() +
                        architectureIdLength.toLong() +
                        TOKENIZER_FINGERPRINT_BYTES.toLong()
                )
                input.readFully(TOKENIZER_FINGERPRINT_BYTES)
            }
            require(
                MessageDigest.isEqual(
                    persistedOptimizerFingerprint,
                    checkpointFingerprintBytes(optimizerConfig.fingerprint)
                )
            ) {
                "ARG6 optimizer configuration fingerprint does not match the active optimizer."
            }
            true
        } catch (error: Exception) {
            ArgusDiagnosticBridge.error(TAG, "ARG6 checkpoint read-back verification failed.", error)
            false
        }
    }

    private class NamedCheckpointTensor private constructor(
        val name: String,
        private val floatValues: FloatArray?,
        private val fp16Values: Float16ParameterArray?
    ) {
        constructor(name: String, values: FloatArray) : this(name, values, null)
        constructor(name: String, values: Float16ParameterArray) : this(name, null, values)

        val size: Int
            get() = when {
                floatValues != null -> floatValues.size
                fp16Values != null -> fp16Values.size
                else -> throw IllegalStateException("Checkpoint tensor has no backing storage.")
            }

        operator fun get(index: Int): Float = when {
            floatValues != null -> floatValues[index]
            fp16Values != null -> fp16Values[index]
            else -> throw IllegalStateException("Checkpoint tensor has no backing storage.")
        }

        operator fun set(index: Int, value: Float) {
            when {
                floatValues != null -> floatValues[index] = value
                fp16Values != null -> fp16Values[index] = value
                else -> throw IllegalStateException("Checkpoint tensor has no backing storage.")
            }
        }
    }

    private data class CheckpointTensorDescriptor(
        val name: String,
        val elementCount: Long,
        val dataType: Int
    )

    private fun checkpointTensors(): List<NamedCheckpointTensor> {
        val list = ArrayList<NamedCheckpointTensor>(9 + layerCount * 39)
        list.add(NamedCheckpointTensor("token.embedding.weight", wEmbed))
        list.add(NamedCheckpointTensor("token.embedding.adam_m", mEmbed))
        list.add(NamedCheckpointTensor("token.embedding.adam_v", vEmbed))
        list.add(NamedCheckpointTensor("lm_head.weight", wHead))
        list.add(NamedCheckpointTensor("lm_head.adam_m", mHead))
        list.add(NamedCheckpointTensor("lm_head.adam_v", vHead))
        list.add(NamedCheckpointTensor("final_norm.scale", finalNormScale))
        list.add(NamedCheckpointTensor("final_norm.scale.adam_m", mFinalNormScale))
        list.add(NamedCheckpointTensor("final_norm.scale.adam_v", vFinalNormScale))
        for (l in 0 until layerCount) {
            val b = blocks[l]
            val prefix = "layers.$l."
            list.add(NamedCheckpointTensor("${prefix}adapter.q.a", b.loraQa))
            list.add(NamedCheckpointTensor("${prefix}adapter.q.b", b.loraQb))
            list.add(NamedCheckpointTensor("${prefix}adapter.v.a", b.loraVa))
            list.add(NamedCheckpointTensor("${prefix}adapter.v.b", b.loraVb))
            list.add(NamedCheckpointTensor("${prefix}adapter.q.a.adam_m", b.mLoraQa))
            list.add(NamedCheckpointTensor("${prefix}adapter.q.b.adam_m", b.mLoraQb))
            list.add(NamedCheckpointTensor("${prefix}adapter.v.a.adam_m", b.mLoraVa))
            list.add(NamedCheckpointTensor("${prefix}adapter.v.b.adam_m", b.mLoraVb))
            list.add(NamedCheckpointTensor("${prefix}adapter.q.a.adam_v", b.vLoraQa))
            list.add(NamedCheckpointTensor("${prefix}adapter.q.b.adam_v", b.vLoraQb))
            list.add(NamedCheckpointTensor("${prefix}adapter.v.a.adam_v", b.vLoraVa))
            list.add(NamedCheckpointTensor("${prefix}adapter.v.b.adam_v", b.vLoraVb))
            list.add(NamedCheckpointTensor("${prefix}attention.query.weight", b.wQ))
            list.add(NamedCheckpointTensor("${prefix}attention.key.weight", b.wK))
            list.add(NamedCheckpointTensor("${prefix}attention.value.weight", b.wV))
            list.add(NamedCheckpointTensor("${prefix}attention.output.weight", b.wO))
            list.add(NamedCheckpointTensor("${prefix}attention.query.adam_m", b.mWQ))
            list.add(NamedCheckpointTensor("${prefix}attention.query.adam_v", b.vWQ))
            list.add(NamedCheckpointTensor("${prefix}attention.key.adam_m", b.mWK))
            list.add(NamedCheckpointTensor("${prefix}attention.key.adam_v", b.vWK))
            list.add(NamedCheckpointTensor("${prefix}attention.value.adam_m", b.mWV))
            list.add(NamedCheckpointTensor("${prefix}attention.value.adam_v", b.vWV))
            list.add(NamedCheckpointTensor("${prefix}attention.output.adam_m", b.mWO))
            list.add(NamedCheckpointTensor("${prefix}attention.output.adam_v", b.vWO))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.gate.weight", b.wGate))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.up.weight", b.wUp))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.down.weight", b.wDown))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.gate.adam_m", b.mWGate))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.gate.adam_v", b.vWGate))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.up.adam_m", b.mWUp))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.up.adam_v", b.vWUp))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.down.adam_m", b.mWDown))
            list.add(NamedCheckpointTensor("${prefix}feed_forward.down.adam_v", b.vWDown))
            list.add(NamedCheckpointTensor("${prefix}normalization.attention.scale", b.attentionNormScale))
            list.add(NamedCheckpointTensor("${prefix}normalization.attention.scale.adam_m", b.mAttentionNormScale))
            list.add(NamedCheckpointTensor("${prefix}normalization.attention.scale.adam_v", b.vAttentionNormScale))
            list.add(NamedCheckpointTensor("${prefix}normalization.feed_forward.scale", b.feedForwardNormScale))
            list.add(NamedCheckpointTensor("${prefix}normalization.feed_forward.scale.adam_m", b.mFeedForwardNormScale))
            list.add(NamedCheckpointTensor("${prefix}normalization.feed_forward.scale.adam_v", b.vFeedForwardNormScale))
        }
        return list
    }

    private fun checkpointFingerprintBytes(hexFingerprint: String): ByteArray {
        require(hexFingerprint.length == TOKENIZER_FINGERPRINT_BYTES * 2) {
            "Checkpoint fingerprint must contain exactly 32 SHA-256 bytes."
        }
        return ByteArray(TOKENIZER_FINGERPRINT_BYTES) { index ->
            val start = index * 2
            hexFingerprint.substring(start, start + 2).toInt(16).toByte()
        }
    }

    private fun writeArg6Checkpoint() {
        ensureVocabCapacity(tokenizer.vocabSize)
        require(vocabCap >= tokenizer.vocabSize) {
            "Embedding capacity is smaller than the active tokenizer vocabulary."
        }

        val target = File(context.filesDir, "argus_model_weights.bin")
        val temporary = File(context.filesDir, "argus_model_weights.bin.tmp")
        val activeModelState = snapshotModelState()
        val architecture = activeModelState.identity.architecture
        val tokenizerState = activeModelState.identity.tokenizer
        val vocabEntries = tokenizer.exportVocab()
        val isLearnedBpe = tokenizerState.algorithm.usesBpeMerges
        val merges = if (isLearnedBpe) tokenizer.exportMerges() else emptyList()
        val tensors = checkpointTensors()
        val architectureIdBytes = architecture.architectureId.toByteArray(Charsets.UTF_8)
        val tokenizerFingerprint = checkpointFingerprintBytes(tokenizerState.snapshotFingerprint)
        val optimizerConfigurationFingerprint =
            checkpointFingerprintBytes(activeModelState.optimizerConfiguration.fingerprint)
        require(architecture.layerCount in 1..32) {
            "ARG6 writer supports 1..32 Transformer blocks."
        }
        require(architectureIdBytes.size in 1..512) {
            "Architecture ID length is invalid."
        }
        require(vocabEntries.size == tokenizerState.vocabularySize) {
            "Tokenizer vocabulary exceeds its configured checkpoint capacity."
        }

        var payloadLength = architectureIdBytes.size.toLong()
        payloadLength = Math.addExact(payloadLength, tokenizerFingerprint.size.toLong())
        payloadLength = Math.addExact(payloadLength, optimizerConfigurationFingerprint.size.toLong())
        for ((token, _) in vocabEntries) {
            val tokenBytes = token.toByteArray(Charsets.UTF_8)
            require(tokenBytes.isNotEmpty() && tokenBytes.size <= tokenizerState.maxTokenLength * 4) {
                "Checkpoint token byte length is invalid."
            }
            payloadLength = Math.addExact(payloadLength, 8L + tokenBytes.size.toLong())
        }
        if (isLearnedBpe) {
            payloadLength = Math.addExact(payloadLength, 4L)
            for ((left, right) in merges) {
                val leftBytes = left.toByteArray(Charsets.UTF_8)
                val rightBytes = right.toByteArray(Charsets.UTF_8)
                payloadLength = Math.addExact(payloadLength, 8L + leftBytes.size.toLong() + rightBytes.size.toLong())
            }
        }
        for (tensor in tensors) {
            val nameBytes = tensor.name.toByteArray(Charsets.UTF_8)
            payloadLength = Math.addExact(payloadLength, 16L + nameBytes.size.toLong())
            payloadLength = Math.addExact(
                payloadLength,
                Math.multiplyExact(tensor.size.toLong(), 4L)
            )
        }

        val header = ByteBuffer.allocate(ARG5_HEADER_SIZE).order(ByteOrder.LITTLE_ENDIAN)
        header.put(MAGIC_0).put(MAGIC_1).put(MAGIC_2).put(MAGIC_6)
        header.putInt(ARG6_CHECKPOINT_VERSION)
        header.putInt(ARG5_HEADER_SIZE)
        header.putInt(architecture.schemaVersion)
        header.putInt(architectureIdBytes.size)
        header.putInt(architecture.layerCount)
        header.putInt(architecture.hiddenSize)
        header.putInt(architecture.attentionHeadCount)
        header.putInt(architecture.feedForwardSize)
        header.putInt(architecture.contextLength)
        header.putInt(architecture.adapterRank)
        header.putInt(vocabEntries.size) // Persist the actual tokenizer entry count.
        header.putInt(vocabCap)
        header.putInt(activeModelState.optimizerStep)
        header.putInt(tokenizerState.schemaVersion)
        header.putInt(tokenizerState.algorithm.checkpointId)
        header.putInt(tokenizerState.maximumVocabularySize)
        header.putInt(tokenizerState.maxTokenLength)
        header.putInt(vocabEntries.size)
        header.putInt(tensors.size)
        header.putLong(payloadLength)
        header.putInt(0) // CRC32 of the payload is patched after streaming.
        header.putInt(ARG6_OPTIMIZER_FINGERPRINT_FLAG)
        require(header.position() == ARG5_HEADER_SIZE) {
            "ARG6 fixed header layout is inconsistent."
        }

        val checksum = CRC32()
        try {
            FileOutputStream(temporary).use { fileOutput ->
                BufferedOutputStream(fileOutput).use { buffered ->
                    buffered.write(header.array())
                    val checked = CheckedOutputStream(buffered, checksum)

                    checked.write(architectureIdBytes)
                    checked.write(tokenizerFingerprint)
                    checked.write(optimizerConfigurationFingerprint)
                    for ((token, id) in vocabEntries) {
                        val tokenBytes = token.toByteArray(Charsets.UTF_8)
                        writeIntLittleEndian(checked, id)
                        writeIntLittleEndian(checked, tokenBytes.size)
                        checked.write(tokenBytes)
                    }

                    if (isLearnedBpe) {
                        writeIntLittleEndian(checked, merges.size)
                        for ((left, right) in merges) {
                            val leftBytes = left.toByteArray(Charsets.UTF_8)
                            val rightBytes = right.toByteArray(Charsets.UTF_8)
                            writeIntLittleEndian(checked, leftBytes.size)
                            checked.write(leftBytes)
                            writeIntLittleEndian(checked, rightBytes.size)
                            checked.write(rightBytes)
                        }
                    }

                    for (tensor in tensors) {
                        val nameBytes = tensor.name.toByteArray(Charsets.UTF_8)
                        writeIntLittleEndian(checked, nameBytes.size)
                        writeLongLittleEndian(checked, tensor.size.toLong())
                        writeIntLittleEndian(checked, FLOAT32_TENSOR_TYPE)
                        checked.write(nameBytes)
                    }

                    for (tensor in tensors) {
                        writeFloatArrayLittleEndian(checked, tensor)
                    }

                    checked.flush()
                    buffered.flush()
                    fileOutput.fd.sync()
                }
            }

            RandomAccessFile(temporary, "rw").use { randomAccessFile ->
                randomAccessFile.seek(CHECKPOINT_CHECKSUM_OFFSET.toLong())
                val checksumBytes = ByteBuffer.allocate(4)
                    .order(ByteOrder.LITTLE_ENDIAN)
                    .putInt(checksum.value.toInt())
                    .array()
                randomAccessFile.write(checksumBytes)
                randomAccessFile.fd.sync()
            }

            Files.move(
                temporary.toPath(),
                target.toPath(),
                StandardCopyOption.REPLACE_EXISTING,
                StandardCopyOption.ATOMIC_MOVE
            )
        } catch (t: Throwable) {
            temporary.delete()
            throw t
        }
    }

    private fun writeIntLittleEndian(output: OutputStream, value: Int) {
        output.write(value and 0xFF)
        output.write((value ushr 8) and 0xFF)
        output.write((value ushr 16) and 0xFF)
        output.write((value ushr 24) and 0xFF)
    }

    private fun writeLongLittleEndian(output: OutputStream, value: Long) {
        for (shift in 0 until 8) {
            output.write(((value ushr (shift * 8)) and 0xFFL).toInt())
        }
    }

    private fun writeFloatArrayLittleEndian(
        output: OutputStream,
        tensor: NamedCheckpointTensor
    ) {
        val buffer = ByteBuffer.allocate(TENSOR_WRITE_BUFFER_BYTES).order(ByteOrder.LITTLE_ENDIAN)
        for (index in 0 until tensor.size) {
            val value = tensor[index]
            require(value.isFinite()) {
                "Cannot save a non-finite value in tensor ${tensor.name}."
            }
            if (buffer.remaining() < Float.SIZE_BYTES) {
                output.write(buffer.array(), 0, buffer.position())
                buffer.clear()
            }
            buffer.putFloat(value)
        }
        if (buffer.position() > 0) {
            output.write(buffer.array(), 0, buffer.position())
        }
    }

    private fun readIntLittleEndian(input: InputStream): Int {
        val b0 = input.read()
        val b1 = input.read()
        val b2 = input.read()
        val b3 = input.read()
        if ((b0 or b1 or b2 or b3) < 0) {
            throw IllegalStateException("Unexpected end of little-endian integer.")
        }
        return b0 or (b1 shl 8) or (b2 shl 16) or (b3 shl 24)
    }

    private fun readLongLittleEndian(input: InputStream): Long {
        var value = 0L
        for (shift in 0 until 8) {
            val next = input.read()
            if (next < 0) {
                throw IllegalStateException("Unexpected end of little-endian long.")
            }
            value = value or (next.toLong() shl (shift * 8))
        }
        return value
    }

    private fun readFloatArrayLittleEndian(
        input: InputStream,
        tensor: NamedCheckpointTensor
    ) {
        val floatsPerChunk = TENSOR_WRITE_BUFFER_BYTES / Float.SIZE_BYTES
        var offset = 0
        while (offset < tensor.size) {
            val chunkCount = min(floatsPerChunk, tensor.size - offset)
            val byteCount = chunkCount * Float.SIZE_BYTES
            val chunk = ByteBuffer.wrap(input.readFully(byteCount))
                .order(ByteOrder.LITTLE_ENDIAN)
            for (index in 0 until chunkCount) {
                val value = chunk.float
                require(value.isFinite()) {
                    "Checkpoint contains a non-finite value in tensor ${tensor.name}."
                }
                tensor[offset + index] = value
            }
            offset += chunkCount
        }
    }

    private fun requireSafeVocabularyCapacity(targetVocabCap: Int) {
        require(targetVocabCap > 0) {
            "Checkpoint vocabulary capacity must be positive."
        }
        if (targetVocabCap == vocabCap) return

        val targetElements = Math.multiplyExact(targetVocabCap.toLong(), dModel.toLong())
        require(targetElements <= Int.MAX_VALUE.toLong()) {
            "Checkpoint vocabulary tensor dimensions exceed JVM array limits."
        }
        // Paired embedding/head rows: two FP16 weights, four FP32 moments,
        // two FP32 sample gradients and optionally two FP32 accumulation buffers.
        val bytesPerPairedElement = if (config.gradientAccumulationEnabled) 36L else 28L
        val newVocabularyArrayBytes = Math.multiplyExact(
            targetElements,
            bytesPerPairedElement
        )
        val runtime = Runtime.getRuntime()
        val availableHeap = runtime.maxMemory() -
            (runtime.totalMemory() - runtime.freeMemory())
        require(newVocabularyArrayBytes.toDouble() <= availableHeap.toDouble() * 0.7) {
            "Checkpoint vocabulary tensors exceed the safe available heap budget."
        }
    }

    private fun expectedCheckpointTensorSizes(targetVocabCap: Int): Map<String, Long> {
        val current = checkpointTensors()
        val dynamicVocabularyTensors = setOf(
            "token.embedding.weight",
            "token.embedding.adam_m",
            "token.embedding.adam_v",
            "lm_head.weight",
            "lm_head.adam_m",
            "lm_head.adam_v"
        )
        val vocabularyElementCount = Math.multiplyExact(targetVocabCap.toLong(), dModel.toLong())
        return current.associate { tensor ->
            tensor.name to if (tensor.name in dynamicVocabularyTensors) {
                vocabularyElementCount
            } else {
                tensor.size.toLong()
            }
        }
    }

    private fun loadArg5Checkpoint(file: File): Boolean =
        loadCheckpointFile(file, ModelCheckpointFormat.ARG5)

    private fun loadArg6Checkpoint(file: File): Boolean =
        loadCheckpointFile(file, ModelCheckpointFormat.ARG6)

    private fun loadCheckpointFile(
        file: File,
        format: ModelCheckpointFormat
    ): Boolean {
        val isArg6 = format == ModelCheckpointFormat.ARG6
        return try {
            require(file.length() >= ARG5_HEADER_SIZE.toLong()) {
                "ARG5 checkpoint is shorter than its fixed header."
            }
            val headerBytes = FileInputStream(file).use { it.readFully(ARG5_HEADER_SIZE) }
            val header = ByteBuffer.wrap(headerBytes).order(ByteOrder.LITTLE_ENDIAN)
            require(
                header.get() == MAGIC_0 && header.get() == MAGIC_1 &&
                    header.get() == MAGIC_2 &&
                    header.get() == (if (isArg6) MAGIC_6 else MAGIC_5)
            ) { "Checkpoint magic does not match the selected format." }
            require(header.int == format.version) {
                "Checkpoint version does not match the selected format."
            }
            require(header.int == ARG5_HEADER_SIZE) {
                "Checkpoint header size does not match."
            }

            val savedArchitectureSchema = header.int
            val architectureIdLength = header.int
            val savedLayerCount = header.int
            val savedDModel = header.int
            val savedNHeads = header.int
            val savedDFf = header.int
            val savedMaxSeq = header.int
            val savedLoraRank = header.int
            val savedVocabSize = header.int
            val savedVocabCap = header.int
            val savedAdamStep = header.int
            val savedTokenizerSchema = header.int
            val savedTokenizerAlgorithm = header.int
            val savedTokenizerMaxVocab = header.int
            val savedTokenizerMaxTokenLength = header.int
            val savedVocabularyEntryCount = header.int
            val savedTensorCount = header.int
            val savedPayloadBytes = header.long
            val savedChecksum = header.int.toLong() and 0xFFFF_FFFFL
            val flags = header.int

            require(savedArchitectureSchema == architectureConfig.schemaVersion) {
                "Checkpoint architecture schema mismatch."
            }
            require(savedLayerCount in 1..32) {
                "Checkpoint layer count must be between 1 and 32: $savedLayerCount."
            }
            require(savedLayerCount == layerCount) {
                "Checkpoint layer count ($savedLayerCount) does not match the active engine ($layerCount)."
            }
            require(
                savedDModel == dModel && savedNHeads == nHeads &&
                    savedDFf == dFf && savedMaxSeq == maxSeqLen &&
                    savedLoraRank == loraRank
            ) { "Checkpoint architecture dimensions do not match the active engine." }
            require(savedVocabSize > 0) {
                "Checkpoint vocabulary size is invalid."
            }
            require(savedVocabCap >= savedVocabSize) {
                "Checkpoint vocabulary capacity is invalid."
            }
            requireSafeVocabularyCapacity(savedVocabCap)
            require(savedAdamStep >= 0) { "Checkpoint optimizer step cannot be negative." }
            require(savedTokenizerSchema == config.tokenizerConfig.schemaVersion) {
                "Checkpoint tokenizer schema mismatch."
            }
            require(savedTokenizerAlgorithm == config.tokenizerConfig.algorithm.checkpointId) {
                "Checkpoint tokenizer algorithm mismatch."
            }
            require(savedTokenizerMaxVocab == config.tokenizerConfig.maxVocabularySize) {
                "Checkpoint tokenizer vocabulary capacity mismatch."
            }
            require(savedTokenizerMaxTokenLength == config.tokenizerConfig.maxTokenLength) {
                "Checkpoint tokenizer token length mismatch."
            }
            require(
                savedVocabularyEntryCount in 1..config.tokenizerConfig.maxVocabularySize
            ) { "Checkpoint vocabulary entry count is invalid." }
            require(savedTensorCount in 1..2048) { "Checkpoint tensor count is invalid: $savedTensorCount." }
            require(architectureIdLength in 1..512) { "Checkpoint architecture ID length is invalid." }
            var minimumPayloadBytes = Math.addExact(
                architectureIdLength.toLong(),
                TOKENIZER_FINGERPRINT_BYTES.toLong()
            )
            if (isArg6) {
                minimumPayloadBytes = Math.addExact(
                    minimumPayloadBytes,
                    TOKENIZER_FINGERPRINT_BYTES.toLong()
                )
            }
            require(savedPayloadBytes >= minimumPayloadBytes) {
                "Checkpoint payload cannot contain its identity manifest."
            }
            require(savedVocabSize == savedVocabularyEntryCount) {
                "ARG5 vocabulary size does not match its entry count."
            }
            val expectedFlags = if (isArg6) ARG6_OPTIMIZER_FINGERPRINT_FLAG else 0
            require(flags == expectedFlags) { "Checkpoint contains unsupported format flags." }
            require(savedPayloadBytes >= 0L) {
                "ARG5 payload byte count cannot be negative."
            }
            val expectedFileLength = Math.addExact(
                ARG5_HEADER_SIZE.toLong(),
                savedPayloadBytes
            )
            require(file.length() == expectedFileLength) {
                "Checkpoint length does not match its payload metadata."
            }

            val checksum = CRC32()
            BufferedInputStream(FileInputStream(file)).use { input ->
                skipFully(input, ARG5_HEADER_SIZE.toLong())
                val buffer = ByteArray(TENSOR_WRITE_BUFFER_BYTES)
                var remaining = savedPayloadBytes
                while (remaining > 0L) {
                    val requested = min(remaining, buffer.size.toLong()).toInt()
                    val count = input.read(buffer, 0, requested)
                    if (count < 0) throw IllegalStateException("Checkpoint payload ended unexpectedly.")
                    checksum.update(buffer, 0, count)
                    remaining -= count.toLong()
                }
                require(input.read() == -1) { "Checkpoint contains trailing bytes." }
            }
            require(checksum.value == savedChecksum) {
                "Checkpoint payload checksum mismatch."
            }

            BufferedInputStream(FileInputStream(file)).use { input ->
                input.readFully(ARG5_HEADER_SIZE)
                val architectureIdBytes = input.readFully(architectureIdLength)
                val savedArchitectureId = String(architectureIdBytes, Charsets.UTF_8)
                require(savedArchitectureId == architectureConfig.architectureId) {
                    "Checkpoint architecture ID mismatch."
                }
                val savedTokenizerFingerprint = input.readFully(TOKENIZER_FINGERPRINT_BYTES)

                var measuredPayloadBytes = Math.addExact(
                    architectureIdLength.toLong(),
                    savedTokenizerFingerprint.size.toLong()
                )
                val savedOptimizerConfigurationFingerprint = if (isArg6) {
                    val fingerprintBytes = input.readFully(TOKENIZER_FINGERPRINT_BYTES)
                    require(
                        MessageDigest.isEqual(
                            fingerprintBytes,
                            checkpointFingerprintBytes(optimizerConfig.fingerprint)
                        )
                    ) {
                        "ARG6 optimizer configuration fingerprint does not match the active optimizer."
                    }
                    measuredPayloadBytes = Math.addExact(
                        measuredPayloadBytes,
                        fingerprintBytes.size.toLong()
                    )
                    optimizerConfig.fingerprint
                } else {
                    null
                }
                val vocabulary = ArrayList<Pair<String, Int>>(savedVocabularyEntryCount)
                repeat(savedVocabularyEntryCount) {
                    val tokenId = readIntLittleEndian(input)
                    val tokenLength = readIntLittleEndian(input)
                    require(
                        tokenLength in 1..(config.tokenizerConfig.maxTokenLength * 4)
                    ) { "ARG5 token byte length is invalid." }
                    val tokenBytes = input.readFully(tokenLength)
                    vocabulary.add(String(tokenBytes, Charsets.UTF_8) to tokenId)
                    measuredPayloadBytes = Math.addExact(
                        measuredPayloadBytes,
                        8L + tokenLength.toLong()
                    )
                }

                val isLearnedBpe = config.tokenizerConfig.algorithm.usesBpeMerges
                val loadedMerges = if (isLearnedBpe) {
                    val mergeCount = readIntLittleEndian(input)
                    require(mergeCount in 0..config.tokenizerConfig.maxVocabularySize) {
                        "ARG5 merge count is invalid: $mergeCount"
                    }
                    measuredPayloadBytes = Math.addExact(measuredPayloadBytes, 4L)
                    val mergeList = ArrayList<Pair<String, String>>(mergeCount)
                    repeat(mergeCount) {
                        val leftLen = readIntLittleEndian(input)
                        require(leftLen in 1..(config.tokenizerConfig.maxTokenLength * 4)) {
                            "ARG5 merge left component length is invalid."
                        }
                        val leftBytes = input.readFully(leftLen)
                        val rightLen = readIntLittleEndian(input)
                        require(rightLen in 1..(config.tokenizerConfig.maxTokenLength * 4)) {
                            "ARG5 merge right component length is invalid."
                        }
                        val rightBytes = input.readFully(rightLen)
                        measuredPayloadBytes = Math.addExact(measuredPayloadBytes, 8L + leftLen.toLong() + rightLen.toLong())
                        mergeList.add(
                            String(leftBytes, Charsets.UTF_8) to String(rightBytes, Charsets.UTF_8)
                        )
                    }
                    mergeList
                } else emptyList()

                val candidateTokenizer = Tokenizer(config.tokenizerConfig)
                candidateTokenizer.importVocab(vocabulary)
                if (isLearnedBpe) {
                    candidateTokenizer.importMerges(loadedMerges)
                }
                require(candidateTokenizer.vocabSize == savedVocabularyEntryCount) {
                    "ARG5 tokenizer vocabulary entry count does not match its metadata."
                }
                val calculatedTokenizerFingerprint =
                    checkpointFingerprintBytes(candidateTokenizer.snapshotFingerprint())
                require(
                    MessageDigest.isEqual(
                        savedTokenizerFingerprint,
                        calculatedTokenizerFingerprint
                    )
                ) {
                    "ARG5 tokenizer snapshot fingerprint does not match its persisted manifest."
                }
                require(savedVocabSize == candidateTokenizer.vocabSize) {
                    "ARG5 tokenizer vocabulary size does not match its metadata."
                }

                val expectedTensorSizes = expectedCheckpointTensorSizes(savedVocabCap)
                require(savedTensorCount == expectedTensorSizes.size) {
                    "ARG5 tensor count ($savedTensorCount) does not match the active engine (${expectedTensorSizes.size})."
                }
                val descriptors = ArrayList<CheckpointTensorDescriptor>(savedTensorCount)
                val descriptorNames = HashSet<String>(savedTensorCount)
                repeat(savedTensorCount) {
                    val nameLength = readIntLittleEndian(input)
                    val elementCount = readLongLittleEndian(input)
                    val dataType = readIntLittleEndian(input)
                    require(nameLength in 1..128) { "ARG5 tensor name length is invalid." }
                    require(elementCount >= 0L) { "ARG5 tensor element count is invalid." }
                    require(dataType == FLOAT32_TENSOR_TYPE) {
                        "ARG5 tensor data type is not supported by the ARG5 trainer."
                    }
                    val rawName = String(input.readFully(nameLength), Charsets.UTF_8)
                    val name = if (
                        !rawName.startsWith("layers.") &&
                        !rawName.startsWith("token.") &&
                        !rawName.startsWith("lm_head.") &&
                        !rawName.startsWith("final_norm.")
                    ) {
                        "layers.0.$rawName"
                    } else {
                        rawName
                    }
                    require(descriptorNames.add(name)) { "ARG5 tensor names must be unique: $name" }
                    val expectedCount = expectedTensorSizes[name]
                        ?: throw IllegalArgumentException("ARG5 contains an unknown tensor: $rawName (resolved as $name).")
                    require(elementCount == expectedCount) {
                        "ARG5 tensor element count for $name does not match the active architecture: got $elementCount, expected $expectedCount."
                    }
                    descriptors.add(
                        CheckpointTensorDescriptor(name, elementCount, dataType)
                    )
                    measuredPayloadBytes = Math.addExact(
                        measuredPayloadBytes,
                        16L + nameLength.toLong()
                    )
                    measuredPayloadBytes = Math.addExact(
                        measuredPayloadBytes,
                        Math.multiplyExact(elementCount, Float.SIZE_BYTES.toLong())
                    )
                }
                require(descriptorNames == expectedTensorSizes.keys) {
                    "ARG5 tensor manifest is incomplete."
                }
                require(measuredPayloadBytes == savedPayloadBytes) {
                    "ARG5 payload size does not match its tensor manifest: measured $measuredPayloadBytes, saved $savedPayloadBytes."
                }

                synchronized(modelLock) {
                    resizeVocabCapacityTo(
                        targetCap = savedVocabCap,
                        restoringCheckpoint = true
                    )
                    tokenizer.importVocab(vocabulary)
                    if (isLearnedBpe) {
                        tokenizer.importMerges(loadedMerges)
                    }
                    val tensorsByName = checkpointTensors().associateBy { it.name }
                    for (descriptor in descriptors) {
                        val targetTensor = tensorsByName[descriptor.name]
                            ?: throw IllegalStateException("ARG5 tensor target is unavailable: ${descriptor.name}")
                        require(targetTensor.size.toLong() == descriptor.elementCount) {
                            "ARG5 tensor target size changed during restoration."
                        }
                        readFloatArrayLittleEndian(input, targetTensor)
                    }
                    adamStep = savedAdamStep
                    activeCheckpointFormat = format
                    checkpointOptimizerConfigurationFingerprint = savedOptimizerConfigurationFingerprint
                }
                require(input.read() == -1) { "Checkpoint tensor payload has trailing bytes." }
            }
            true
        } catch (e: Exception) {
            ArgusDiagnosticBridge.error(TAG, "Checkpoint load failed", e)
            false
        }
    }

    private fun skipFully(input: InputStream, count: Long) {
        var remaining = count
        while (remaining > 0L) {
            val skipped = input.skip(remaining)
            if (skipped > 0L) {
                remaining -= skipped
            } else {
                if (input.read() < 0) {
                    throw IllegalStateException("Unexpected end of checkpoint stream.")
                }
                remaining--
            }
        }
    }

    fun loadCheckpointIfExists(): Boolean {
        checkpointStateVerified = false
        val file = File(context.filesDir, "argus_model_weights.bin")
        if (!file.isFile) {
            checkpointRestoreBlocked = false
            return false
        }
        checkpointRestoreBlocked = true
        if (file.length() < 4L) return false

        val restored = try {
            val magic = FileInputStream(file).use { it.readFully(4) }
            val format = when {
                magic[0] == MAGIC_0 &&
                    magic[1] == MAGIC_1 &&
                    magic[2] == MAGIC_2 &&
                    magic[3] == MAGIC_6 -> ModelCheckpointFormat.ARG6
                magic[0] == MAGIC_0 &&
                    magic[1] == MAGIC_1 &&
                    magic[2] == MAGIC_2 &&
                    magic[3] == MAGIC_5 -> ModelCheckpointFormat.ARG5
                else -> null
            }

            when (format) {
                ModelCheckpointFormat.ARG6 -> loadArg6Checkpoint(file)
                ModelCheckpointFormat.ARG5 -> loadArg5Checkpoint(file)
                null -> {
                    ArgusDiagnosticBridge.warning(TAG, "Pre-release checkpoint format is unsupported by the current clean-break model.")
                    false
                }
            }
        } catch (exception: Exception) {
            ArgusDiagnosticBridge.error(TAG, "Checkpoint header read failed", exception)
            false
        }

        synchronized(modelLock) {
            checkpointStateVerified = restored
            if (restored) checkpointRestoreBlocked = false
        }
        if (restored) {
            // The parser verified the complete file and restored every host model
            // and optimizer tensor. These arrays are authoritative now; stale Vulkan
            // replicas must be destroyed rather than read back over the restored state.
            computeBackend.markCheckpointRestoredAsAuthoritative()
            val tokenizerArtifact = synchronized(modelLock) {
                tokenizer.exportTokenizerJson() to tokenizer.snapshotFingerprint()
            }
            try {
                persistTokenizerJsonArtifact(
                    serialized = tokenizerArtifact.first,
                    fingerprint = tokenizerArtifact.second
                )
            } catch (artifactError: Exception) {
                ArgusDiagnosticBridge.warning(
                    TAG,
                    "A verified checkpoint was restored, but tokenizer.json could not be regenerated.",
                    artifactError
                )
            }
        }
        return restored
    }

    private fun InputStream.readFully(size: Int): ByteArray {
        val buf = ByteArray(size)
        var offset = 0
        while (offset < size) {
            val r = read(buf, offset, size - offset)
            if (r == -1) throw IllegalStateException("EOF sebelum selesai membaca $size bytes (terbaca $offset)")
            offset += r
        }
        return buf
    }
}