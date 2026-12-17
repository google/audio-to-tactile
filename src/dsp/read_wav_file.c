/* Copyright 2019, 2021-2022 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 *
 * For details on the WAV file format, see for instance
 * http://www-mmsp.ece.mcgill.ca/Documents/AudioFormats/WAVE/WAVE.html.
 */

#include "dsp/read_wav_file.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "dsp/logging.h"
#include "dsp/read_wav_file_generic.h"
#include "dsp/read_wav_info.h"

static size_t ReadBytes(void* bytes, size_t num_bytes, void* io_ptr) {
  return fread(bytes, 1, num_bytes, (FILE*)io_ptr);
}

static int Seek(size_t num_bytes, void* io_ptr) {
  return fseek((FILE*)io_ptr, num_bytes, SEEK_CUR);
}

static int EndOfFile(void* io_ptr) {
  return feof((FILE*)io_ptr);
}

static WavReader WavReaderLocal(FILE* f) {
  WavReader w;
  w.read_fun = ReadBytes;
  w.seek_fun = Seek;
  w.eof_fun = EndOfFile;
  w.custom_chunk_fun = NULL;
  w.io_ptr = f;
  return w;
}

int ReadWavHeader(FILE* f, ReadWavInfo* info) {
  WavReader w = WavReaderLocal(f);
  return ReadWavHeaderGeneric(&w, info);
}

size_t Read16BitWavSamples(FILE* f, ReadWavInfo* info,
                           int16_t* samples, size_t num_samples) {
  WavReader w = WavReaderLocal(f);
  return Read16BitWavSamplesGeneric(&w, info, samples, num_samples);
}

size_t ReadWavSamples(FILE* f, ReadWavInfo* info,
                      int32_t* samples, size_t num_samples) {
  WavReader w = WavReaderLocal(f);
  return ReadWavSamplesGeneric(&w, info, samples, num_samples);
}

int16_t* Read16BitWavFile(const char* file_name, size_t* num_samples,
                          int* num_channels, int* sample_rate_hz) {
  if (file_name == NULL || num_samples == NULL ||
      num_channels == NULL || sample_rate_hz == NULL) {
    return NULL;
  }

  FILE* f = fopen(file_name, "rb");
  WavReader w = WavReaderLocal(f);
  int16_t* samples = NULL;
  ReadWavInfo info;

  if (!f) {
    LOG_ERROR("Error: Failed to open \"%s\" for reading: %s\n", file_name,
              strerror(errno));
    return NULL;
  }
  if (!ReadWavHeaderGeneric(&w, &info)) {
    goto fail;
  }

  *num_channels = info.num_channels;
  *sample_rate_hz = info.sample_rate_hz;

  /* Same requirements as Read16BitWavSamplesGeneric. */
  if (!(info.bit_depth == 8 || info.bit_depth == 16) ||
      info.destination_alignment_bytes != 2 ||
      info.sample_format != kInt16) {
    LOG_ERROR(
        "Error: Read16BitWavFile requires 16-bit PCM or 8-bit mu-law "
        "(got bit_depth=%d).\n",
        info.bit_depth);
    goto fail;
  }
  samples = (int16_t*)ReadAllWavSamplesGeneric(&w, &info, num_samples);
  if (samples == NULL) { goto fail; }
  if (fclose(f)) { goto fail; }
  return samples;

fail:  /* Clean up on failure. */
  if (samples != NULL) { free(samples); }
  *num_samples = 0;
  *num_channels = 0;
  *sample_rate_hz = 0;
  fclose(f);
  w.has_error = 1;  /* Set the error flag, just in case the caller checks. */
  return NULL;
}

static void InPlaceFloatToInt32Conversion(size_t num_elements, void* input) {
  CHECK(sizeof(int32_t) == 4);
  CHECK(sizeof(float) == 4);

  unsigned char* bytes = input;
  size_t i;
  for (i = 0; i < num_elements; ++i, bytes += 4) {
    float sample_f32;
    memcpy(&sample_f32, bytes, 4);

    int32_t input_int;
    if (sample_f32 != sample_f32 /* isnan(sample_f32) */) {
      input_int = 0;
    } else {
      sample_f32 *= 2147483648.0f;  /* Scale [-1, 1] to int32_t range. */
      /* Beware that 32-bit float cannot represent INT32_MAX exactly,
       * (float)INT32_MAX = 2147483648.0f, which is off by one and would
       * overflow if casted to int32_t.
       */
      if (sample_f32 >= (float)INT32_MAX) {
        input_int = INT32_MAX;
      } else if (sample_f32 <= (float)INT32_MIN) {
        input_int = INT32_MIN;
      } else {
        input_int = (int32_t)sample_f32;
      }
    }

    memcpy(bytes, &input_int, 4);
  }
}

int32_t* ReadWavFile(const char* file_name, size_t* num_samples,
                     int* num_channels, int* sample_rate_hz) {
  if (file_name == NULL || num_samples == NULL ||
      num_channels == NULL || sample_rate_hz == NULL) {
    return NULL;
  }

  FILE* f = fopen(file_name, "rb");
  WavReader w = WavReaderLocal(f);
  int32_t* samples = NULL;
  ReadWavInfo info;

  if (!f) {
    LOG_ERROR("Error: Failed to open \"%s\" for reading: %s\n", file_name,
              strerror(errno));
    return NULL;
  }
  if (!ReadWavHeaderGeneric(&w, &info)) {
    goto fail;
  }

  *num_channels = info.num_channels;
  *sample_rate_hz = info.sample_rate_hz;

  if (info.sample_format == kInt16) {
    /* Upgrade from 16-bit samples to 32-bit samples. */
    info.destination_alignment_bytes = 4;
    info.sample_format = kInt32;
  }

  /* This allocation is fine even if the sample type is float because we assert
   * in read_wav_file_generic.c that sizeof(float) == 4.
   */
  samples = (int32_t*)ReadAllWavSamplesGeneric(&w, &info, num_samples);
  if (samples == NULL) { goto fail; }

  /* Do an in-place conversion to int32 when sample type is float. */
  if (info.sample_format == kFloat) {
    InPlaceFloatToInt32Conversion(*num_samples, samples);
  }

  if (fclose(f)) { goto fail; }
  return samples;

fail:  /* Clean up on failure. */
  if (samples != NULL) { free(samples); }
  *num_samples = 0;
  *num_channels = 0;
  *sample_rate_hz = 0;
  fclose(f);
  w.has_error = 1;  /* Set the error flag, just in case the caller checks. */
  return NULL;
}
