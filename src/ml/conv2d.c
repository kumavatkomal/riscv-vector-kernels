/**
 * @file conv2d.c
 * @brief 2D Convolution using im2col + GEMM with RISC-V Vector Extension
 *
 * Implements 2D convolution as used in Convolutional Neural Networks (CNNs).
 * Strategy: im2col transformation converts conv2d into matrix multiplication,
 * leveraging the already-optimized GEMM kernel for maximum performance.
 *
 * im2col: Rearranges input patches into columns of a matrix
 * GEMM:   Multiplies reshaped kernel with column matrix
 *
 * Memory Layout:
 * - Input:  [H, W, C_in]  (HWC / channels-last)
 * - Kernel: [Kh, Kw, C_in, C_out]
 * - Output: [H_out, W_out, C_out]
 *
 * @author Yashodip More
 * @date 2026
 */

#include "rovkl.h"
#include "rovkl_internal.h"

/*===========================================================================*/
/*  im2col Transformation (Internal)                                          */
/*===========================================================================*/

/**
 * @brief im2col: flatten input patches into column matrix
 *
 * For each output position (oh, ow), extracts the input patch
 * [oh*stride-pad : oh*stride-pad+Kh, ow*stride-pad : ow*stride-pad+Kw, :]
 * and arranges it as a column of the output matrix.
 *
 * Output shape: [H_out * W_out, Kh * Kw * C_in]
 *
 * Zero-padding is handled by checking bounds and inserting zeros
 * for out-of-bounds positions.
 */
void rovkl_im2col_f32(
    const float* ROVKL_RESTRICT input,
    float*       ROVKL_RESTRICT col_buffer,
    size_t H, size_t W, size_t C_in,
    size_t Kh, size_t Kw,
    size_t stride, size_t padding,
    size_t H_out, size_t W_out
) {
    size_t col_width = Kh * Kw * C_in;
    size_t col_idx = 0;

    for (size_t oh = 0; oh < H_out; oh++) {
        for (size_t ow = 0; ow < W_out; ow++) {
            /* Starting position in input (with padding offset) */
            int ih_start = (int)(oh * stride) - (int)padding;
            int iw_start = (int)(ow * stride) - (int)padding;

            size_t patch_idx = 0;
            for (size_t kh = 0; kh < Kh; kh++) {
                for (size_t kw = 0; kw < Kw; kw++) {
                    int ih = ih_start + (int)kh;
                    int iw = iw_start + (int)kw;

                    if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
                        /*
                         * Copy C_in channels from input[ih][iw][:]
                         * Using RVV for the channel copy (contiguous memory).
                         */
                        const float* src = &input[((size_t)ih * W + (size_t)iw) * C_in];
                        float* dst = &col_buffer[col_idx * col_width + patch_idx];

                        size_t remaining = C_in;
                        size_t c = 0;
                        while (remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m8(remaining);
                            vfloat32m8_t vdata = __riscv_vle32_v_f32m8(&src[c], vl);
                            __riscv_vse32_v_f32m8(&dst[c], vdata, vl);
                            c += vl;
                            remaining -= vl;
                        }
                    } else {
                        /* Zero-padding: fill with zeros */
                        float* dst = &col_buffer[col_idx * col_width + patch_idx];
                        size_t remaining = C_in;
                        size_t c = 0;
                        while (remaining > 0) {
                            size_t vl = __riscv_vsetvl_e32m8(remaining);
                            vfloat32m8_t vzero = __riscv_vfmv_v_f_f32m8(0.0f, vl);
                            __riscv_vse32_v_f32m8(&dst[c], vzero, vl);
                            c += vl;
                            remaining -= vl;
                        }
                    }

                    patch_idx += C_in;
                }
            }

            col_idx++;
        }
    }
}

/*===========================================================================*/
/*  Conv2D - RVV Optimized (im2col + GEMM)                                   */
/*===========================================================================*/

rovkl_status_t rovkl_conv2d_f32(
    const float* ROVKL_RESTRICT input,
    const float* ROVKL_RESTRICT kernel,
    float*       ROVKL_RESTRICT output,
    size_t H, size_t W, size_t C_in,
    size_t Kh, size_t Kw,
    size_t C_out,
    size_t stride,
    size_t padding
) {
    ROVKL_CHECK_NULL(input);
    ROVKL_CHECK_NULL(kernel);
    ROVKL_CHECK_NULL(output);
    ROVKL_CHECK_SIZE(H);
    ROVKL_CHECK_SIZE(W);
    ROVKL_CHECK_SIZE(C_in);
    ROVKL_CHECK_SIZE(Kh);
    ROVKL_CHECK_SIZE(Kw);
    ROVKL_CHECK_SIZE(C_out);
    ROVKL_CHECK_SIZE(stride);

    /* Compute output dimensions */
    size_t H_out = (H + 2 * padding - Kh) / stride + 1;
    size_t W_out = (W + 2 * padding - Kw) / stride + 1;

    if (H_out == 0 || W_out == 0) {
        return ROVKL_ERR_INVALID_PARAM;
    }

    /*
     * im2col buffer: [H_out * W_out] x [Kh * Kw * C_in]
     * This is the bottleneck memory allocation - can be large for
     * high-resolution inputs. For production, consider streaming/tiling.
     */
    size_t col_rows = H_out * W_out;
    size_t col_cols = Kh * Kw * C_in;
    size_t col_size = col_rows * col_cols;

    float* col_buffer = (float*)malloc(col_size * sizeof(float));
    if (!col_buffer) {
        return ROVKL_ERR_ALLOC;
    }

    /* Step 1: im2col transformation */
    rovkl_im2col_f32(
        input, col_buffer,
        H, W, C_in, Kh, Kw,
        stride, padding,
        H_out, W_out
    );

    /*
     * Step 2: GEMM
     *
     * output[H_out*W_out, C_out] = col_buffer[H_out*W_out, Kh*Kw*C_in]
     *                              * kernel[Kh*Kw*C_in, C_out]
     *
     * A = col_buffer (M x K where M = H_out*W_out, K = Kh*Kw*C_in)
     * B = kernel     (K x N where N = C_out)
     * C = output     (M x N)
     */
    rovkl_status_t status = rovkl_gemm_f32(
        col_rows,           /* M: output spatial positions */
        C_out,              /* N: output channels */
        col_cols,           /* K: flattened kernel size */
        1.0f,               /* alpha */
        col_buffer,         /* A (im2col result) */
        col_cols,           /* lda */
        kernel,             /* B (kernel weights) */
        C_out,              /* ldb */
        0.0f,               /* beta (overwrite output) */
        output,             /* C */
        C_out               /* ldc */
    );

    free(col_buffer);
    return status;
}

/*===========================================================================*/
/*  Scalar Reference Conv2D                                                    */
/*===========================================================================*/

void rovkl_conv2d_f32_scalar(
    const float* input,
    const float* kernel,
    float* output,
    size_t H, size_t W, size_t C_in,
    size_t Kh, size_t Kw,
    size_t C_out,
    size_t stride,
    size_t padding
) {
    size_t H_out = (H + 2 * padding - Kh) / stride + 1;
    size_t W_out = (W + 2 * padding - Kw) / stride + 1;

    for (size_t oh = 0; oh < H_out; oh++) {
        for (size_t ow = 0; ow < W_out; ow++) {
            for (size_t oc = 0; oc < C_out; oc++) {
                float sum = 0.0f;

                for (size_t kh = 0; kh < Kh; kh++) {
                    for (size_t kw = 0; kw < Kw; kw++) {
                        int ih = (int)(oh * stride + kh) - (int)padding;
                        int iw = (int)(ow * stride + kw) - (int)padding;

                        if (ih >= 0 && ih < (int)H && iw >= 0 && iw < (int)W) {
                            for (size_t ic = 0; ic < C_in; ic++) {
                                float input_val = input[((size_t)ih * W + (size_t)iw) * C_in + ic];
                                float kernel_val = kernel[((kh * Kw + kw) * C_in + ic) * C_out + oc];
                                sum += input_val * kernel_val;
                            }
                        }
                    }
                }

                output[(oh * W_out + ow) * C_out + oc] = sum;
            }
        }
    }
}
