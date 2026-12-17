/* Copyright 2019, 2021 Google LLC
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
 */

#include "src/dsp/read_wav_file_generic.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "src/dsp/logging.h"
#include "src/dsp/read_wav_info.h"
#include "src/dsp/serialize.h"

/* A 48kHz mono WAV file with int16_t samples {7, -2, INT16_MAX, INT16_MIN}.
 * See read_wav_file_test for more details about how this was generated.  */
static const uint8_t kTest16BitMonoWavFile[52] = {
/*  R    I    F    F                      W    A    V   E   f    m    t    _ */
    82,  73,  70,  70,  44,  0,  0,   0,  87,  65,  86, 69, 102, 109, 116, 32,
    16,  0,   0,   0,   1,   0,  1,   0,  128, 187, 0,  0,  0,   119, 1,   0,
/*                      d    a   t    a                                      */
    2,   0,   16,  0,   100, 97, 116, 97, 8,   0,   0,  0,  7,   0,   254, 255,
    255, 127, 0,   128};

/* A WAV file encoded with a nonstandard chunk denoted by tag 'cust'. */
static const uint8_t kNonStandardWavFile[56] = {
/*  R    I   F   F                        W    A    V   E   f    m    t    _ */
    82,  73, 70, 70,  48,  0,   0,   0,   87,  65,  86, 69, 102, 109, 116, 32,
    16,  0,  0,  0,   1,   0,   1,   0,   128, 187, 0,  0,  0,   119, 1,   0,
/*                    c    u    s    t                      a    d    p    r */
    2,   0,  16, 0,   99,  117, 115, 116, 4,   0,   0,  0,  97,  100, 112, 114,
/*  d    a    t    a                                     */
    100, 97,  116, 97,  0,   0,   0,   0};

/* A 48kHz mono WAV file with int24 samples made from
 * int16 samples {7, -2, INT16_MAX, INT16_MIN}. */
static const uint8_t kTest24BitMonoWavFile[92] = {
/* R    I    F    F                   W    A    V    E    f    m    t    _ */
   82, 73, 70, 70, 84,  0,   0,  0,   87,  65,  86,  69,  102, 109, 116, 32,
   40, 0,  0,  0,  254, 255, 1,  0,   128, 187, 0,   0,   128, 50,  2,   0,
   3,  0,  24, 0,  22,  0,   24, 0,   4,   0,   0,   0,   1,   0,   0,   0,
/*                                                        f    a    c    t   */
   0,  0,  16, 0,  128, 0,   0,  170, 0,   56,  155, 113, 102, 97,  99,  116,
/*                                      d    a    t    a                     */
   4,  0,  0,  0,   4,   0,   0,   0,   100, 97,  116, 97,  12,  0,   0,   0,
   0,  7,  0,  0,   254, 255, 0,   255, 127, 0,   0,   128};

struct TestData {
  uint8_t /* bool */ found_custom_chunk;
  char custom_chunk_contents[4];  /* We know the chunk is of size 4. */
  int chunk_size;
  FILE* f;
};

typedef struct TestData TestData;

TestData MakeTestData(FILE* file) {
  TestData data;
  data.found_custom_chunk = 0;
  memset(data.custom_chunk_contents, 0, 4);
  data.chunk_size = 0;
  data.f = file;
  return data;
}

/* An implementation of standard I/O callbacks. */
static int Seek(size_t num_bytes, void* io_ptr) {
  return fseek(((TestData*)(io_ptr))->f, num_bytes, SEEK_CUR);
}

static int EndOfFile(void* io_ptr) {
  return feof(((TestData*)(io_ptr))->f);
}

static size_t ReadBytes(void* bytes, size_t num_bytes, void* io_ptr) {
  return fread(bytes, 1, num_bytes, ((TestData*)(io_ptr))->f);
}

static void HandleCustomChunk(
    char (*id)[4], const void * data, size_t num_bytes, void* io_ptr) {
  TestData* result = (TestData*)(io_ptr);
  result->found_custom_chunk = 1;
  if (memcmp(*id, "cust", 4) == 0) {
    if (num_bytes <= 4) {
      memcpy(result->custom_chunk_contents, data, num_bytes);
    }
    result->chunk_size = num_bytes;
  }
}

static WavReader CustomChunkWavReader(TestData* data) {
  WavReader w;
  w.read_fun = ReadBytes;
  w.seek_fun = Seek;
  w.eof_fun = EndOfFile;
  w.custom_chunk_fun = HandleCustomChunk;
  w.io_ptr = data;
  return w;
}

static void WriteBytesAsFile(const char* file_name,
                             const uint8_t* bytes, size_t num_bytes) {
  FILE* f = CHECK_NOTNULL(fopen(file_name, "wb"));
  CHECK(fwrite(bytes, 1, num_bytes, f) == num_bytes);
  fclose(f);
}

static void TestReadMonoWav(void) {
  puts("TestReadMonoWav");
  const char* wav_file_name = NULL;
  FILE* f;
  ReadWavInfo info;

  wav_file_name = CHECK_NOTNULL(tmpnam(NULL));
  WriteBytesAsFile(wav_file_name, kTest16BitMonoWavFile, 52);

  f = CHECK_NOTNULL(fopen(wav_file_name, "rb"));

  TestData data = MakeTestData(f);
  WavReader reader = CustomChunkWavReader(&data);
  CHECK(ReadWavHeaderGeneric(&reader, &info));
  CHECK(info.num_channels == 1);
  CHECK(info.sample_rate_hz == 48000);
  CHECK(info.remaining_samples == 4);

  CHECK(!data.found_custom_chunk);

  fclose(f);
}

static void TestNonstandardWavFile(void) {
  puts("TestNonstandardWavFile");
  const char* wav_file_name = NULL;
  FILE* f;
  ReadWavInfo info;

  wav_file_name = CHECK_NOTNULL(tmpnam(NULL));
  WriteBytesAsFile(wav_file_name, kNonStandardWavFile, 56);

  f = CHECK_NOTNULL(fopen(wav_file_name, "rb"));

  TestData data = MakeTestData(f);
  WavReader reader = CustomChunkWavReader(&data);
  CHECK(ReadWavHeaderGeneric(&reader, &info));
  CHECK(info.num_channels == 1);
  CHECK(info.sample_rate_hz == 48000);
  CHECK(info.remaining_samples == 0);
  CHECK(data.found_custom_chunk);
  CHECK(memcmp(data.custom_chunk_contents, "adpr", 4) == 0);
  CHECK(data.chunk_size == 4);

  fclose(f);
}

/* In both test WAV files, the first chunk after "fmt " has its size at byte 40.
 * That is the "cust" chunk in kNonStandardWavFile and the "data" chunk in
 * kTest16BitMonoWavFile. */
#define kChunkAfterFmtSizeOffset 40

/* A chunk size far beyond the size of the test files. */
#define kHugeChunkSize UINT32_C(0xFFFFFFF0)

static void TestCustomChunkSizeBeyondInput(void) {
  puts("TestCustomChunkSizeBeyondInput");
  uint8_t wav[sizeof(kNonStandardWavFile)];
  const char* wav_file_name = NULL;
  FILE* f;
  ReadWavInfo info;

  memcpy(wav, kNonStandardWavFile, sizeof(wav));
  LittleEndianWriteU32(kHugeChunkSize, wav + kChunkAfterFmtSizeOffset);
  wav_file_name = CHECK_NOTNULL(tmpnam(NULL));
  WriteBytesAsFile(wav_file_name, wav, sizeof(wav));

  f = CHECK_NOTNULL(fopen(wav_file_name, "rb"));
  TestData data = MakeTestData(f);
  WavReader reader = CustomChunkWavReader(&data);
  /* Reading fails at the end of the file, before the custom chunk callback. */
  CHECK(!ReadWavHeaderGeneric(&reader, &info));
  CHECK(!data.found_custom_chunk);

  fclose(f);
  remove(wav_file_name);
}

/* Writes the `wav_size` bytes at `wav` to a file, reads it with
 * ReadAllWavSamplesGeneric, and checks the samples are
 * {7, -2, INT16_MAX, INT16_MIN}. */
static void CheckReadAllWavSamples(const uint8_t* wav, size_t wav_size) {
  const char* wav_file_name = NULL;
  FILE* f;
  ReadWavInfo info;
  size_t num_samples = 0;
  int16_t* samples;

  wav_file_name = CHECK_NOTNULL(tmpnam(NULL));
  WriteBytesAsFile(wav_file_name, wav, wav_size);

  f = CHECK_NOTNULL(fopen(wav_file_name, "rb"));
  TestData data = MakeTestData(f);
  WavReader reader = CustomChunkWavReader(&data);
  CHECK(ReadWavHeaderGeneric(&reader, &info));
  samples = (int16_t*)CHECK_NOTNULL(
      ReadAllWavSamplesGeneric(&reader, &info, &num_samples));
  CHECK(num_samples == 4);
  CHECK(samples[0] == 7);
  CHECK(samples[1] == -2);
  CHECK(samples[2] == INT16_MAX);
  CHECK(samples[3] == INT16_MIN);

  free(samples);
  fclose(f);
  remove(wav_file_name);
}

static void TestReadAllWavSamples(void) {
  puts("TestReadAllWavSamples");
  CheckReadAllWavSamples(kTest16BitMonoWavFile, sizeof(kTest16BitMonoWavFile));
}

static void TestReadAllWavSamplesDataChunkSizeBeyondInput(void) {
  puts("TestReadAllWavSamplesDataChunkSizeBeyondInput");
  uint8_t wav[sizeof(kTest16BitMonoWavFile)];
  memcpy(wav, kTest16BitMonoWavFile, sizeof(wav));
  LittleEndianWriteU32(kHugeChunkSize, wav + kChunkAfterFmtSizeOffset);
  /* Only the 4 samples actually in the file are read. */
  CheckReadAllWavSamples(wav, sizeof(wav));
}

static void TestRead16BitWavSamplesUnsupportedFormat(void) {
  const char* wav_file_name = NULL;
  FILE* f;
  ReadWavInfo info;
  int16_t samples[4] = {11, 22, 33, 44};
  TestData data;
  WavReader reader;

  puts("TestRead16BitWavSamplesUnsupportedFormat");

  wav_file_name = CHECK_NOTNULL(tmpnam(NULL));
  WriteBytesAsFile(wav_file_name, kTest24BitMonoWavFile,
                   sizeof(kTest24BitMonoWavFile));

  f = CHECK_NOTNULL(fopen(wav_file_name, "rb"));
  data = MakeTestData(f);
  reader = CustomChunkWavReader(&data);
  CHECK(ReadWavHeaderGeneric(&reader, &info));
  CHECK(info.bit_depth == 24);
  CHECK(info.remaining_samples == 4);
  CHECK(Read16BitWavSamplesGeneric(&reader, &info, samples, 4) == 0);
  CHECK(reader.has_error == 1);
  CHECK(info.remaining_samples == 4);
  CHECK(samples[0] == 11 && samples[1] == 22 &&
        samples[2] == 33 && samples[3] == 44);
  CHECK(Read16BitWavSamplesGeneric(NULL, &info, samples, 4) == 0);
  fclose(f);

  WriteBytesAsFile(wav_file_name, kTest16BitMonoWavFile,
                   sizeof(kTest16BitMonoWavFile));
  f = CHECK_NOTNULL(fopen(wav_file_name, "rb"));
  data = MakeTestData(f);
  reader = CustomChunkWavReader(&data);
  CHECK(ReadWavHeaderGeneric(&reader, &info));
  CHECK(info.remaining_samples == 4);

  info.destination_alignment_bytes = 4;
  CHECK(Read16BitWavSamplesGeneric(&reader, &info, samples, 4) == 0);
  CHECK(reader.has_error == 1);
  CHECK(info.remaining_samples == 4);

  reader.has_error = 0;
  info.destination_alignment_bytes = 2;
  info.sample_format = kInt32;
  CHECK(Read16BitWavSamplesGeneric(&reader, &info, samples, 4) == 0);
  CHECK(reader.has_error == 1);
  CHECK(info.remaining_samples == 4);

  reader.has_error = 0;
  info.bit_depth = 64;
  info.destination_alignment_bytes = 4;
  info.sample_format = kFloat;
  CHECK(Read16BitWavSamplesGeneric(&reader, &info, samples, 4) == 0);
  CHECK(reader.has_error == 1);
  CHECK(info.remaining_samples == 4);

  reader.has_error = 0;
  CHECK(Read16BitWavSamplesGeneric(&reader, NULL, samples, 4) == 0);
  CHECK(reader.has_error == 1);
  CHECK(Read16BitWavSamplesGeneric(NULL, NULL, samples, 4) == 0);

  fclose(f);
  remove(wav_file_name);
}

int main(int argc, char** argv) {
  srand(0);
  TestReadMonoWav();
  TestNonstandardWavFile();
  TestCustomChunkSizeBeyondInput();
  TestReadAllWavSamples();
  TestReadAllWavSamplesDataChunkSizeBeyondInput();
  TestRead16BitWavSamplesUnsupportedFormat();

  puts("PASS");
  return EXIT_SUCCESS;
}
