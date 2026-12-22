/*
 * Copyright 2025 LiveKit, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "livekit/video_decoder_factory.h"

#include <algorithm>
#include <memory>
#include <utility>

#include <modules/video_coding/codecs/av1/av1_svc_config.h>
#include "api/environment/environment.h"
#include "api/video_codecs/av1_profile.h"
#include "api/video_codecs/sdp_video_format.h"
#include "livekit/objc_video_factory.h"
#include "media/base/media_constants.h"
#include "modules/video_coding/codecs/h264/include/h264.h"
#include "modules/video_coding/codecs/vp8/include/vp8.h"
#include "modules/video_coding/codecs/vp9/include/vp9.h"
#include "modules/video_coding/include/video_error_codes.h"
#include "rtc_base/logging.h"

#if defined(RTC_DAV1D_IN_INTERNAL_DECODER_FACTORY)
#include "modules/video_coding/codecs/av1/dav1d_decoder.h"  // nogncheck
#endif

#ifdef WEBRTC_ANDROID
#include "livekit/android.h"
#endif

#if defined(USE_NVIDIA_VIDEO_CODEC)
#include "nvidia/nvidia_decoder_factory.h"
#endif

namespace livekit_ffi {

namespace {
// H264Decoder::IsSupported() only reflects the WEBRTC_USE_H264 build flag;
// desktop prebuilts link an FFmpeg without the H.264 codec, which only
// surfaces when Configure() fails at runtime ("FFmpeg H.264 decoder not
// found"). Probe once so the SDP does not advertise decode support the
// internal decoder cannot deliver.
bool IsInternalH264DecoderAvailable() {
  if (!webrtc::H264Decoder::IsSupported()) {
    RTC_LOG(LS_WARNING) << "Internal H264 decoder not compiled in "
                           "(WEBRTC_USE_H264 off)";
    return false;
  }
  auto decoder = webrtc::H264Decoder::Create();
  if (!decoder) {
    RTC_LOG(LS_WARNING) << "H264Decoder::Create() returned null";
    return false;
  }
  webrtc::VideoDecoder::Settings settings;
  settings.set_codec_type(webrtc::kVideoCodecH264);
  if (!decoder->Configure(settings)) {
    RTC_LOG(LS_WARNING) << "Internal H264 decoder failed to configure; "
                           "FFmpeg likely lacks the H.264 codec";
    return false;
  }
  return true;
}

#if defined(RTC_DAV1D_IN_INTERNAL_DECODER_FACTORY)
// dav1d with a few threads instead of one per CPU core.
//
// WebRTC tells a decoder of every core, and dav1d starts that many workers with their own
// buffers for each stream. Realtime encoders write a frame as one tile, or a few when it is
// large, and beyond that dav1d finds nothing to do in parallel: a 4K stream decodes no faster
// on 16 threads than on 4.
class Dav1dWithFewThreads : public webrtc::VideoDecoder {
 public:
  explicit Dav1dWithFewThreads(std::unique_ptr<webrtc::VideoDecoder> decoder)
      : decoder_(std::move(decoder)) {}

  bool Configure(const Settings& settings) override {
    constexpr int kMaxThreads = 4;
    Settings limited = settings;
    limited.set_number_of_cores(
        std::min(settings.number_of_cores(), kMaxThreads));
    return decoder_->Configure(limited);
  }
  int32_t Decode(const webrtc::EncodedImage& image,
                 int64_t render_time_ms) override {
    return decoder_->Decode(image, render_time_ms);
  }
  int32_t Decode(const webrtc::EncodedImage& image,
                 bool missing_frames,
                 int64_t render_time_ms) override {
    return decoder_->Decode(image, missing_frames, render_time_ms);
  }
  int32_t RegisterDecodeCompleteCallback(
      webrtc::DecodedImageCallback* callback) override {
    return decoder_->RegisterDecodeCompleteCallback(callback);
  }
  int32_t Release() override { return decoder_->Release(); }
  DecoderInfo GetDecoderInfo() const override {
    return decoder_->GetDecoderInfo();
  }
  const char* ImplementationName() const override {
    return decoder_->ImplementationName();
  }

 private:
  const std::unique_ptr<webrtc::VideoDecoder> decoder_;
};
#endif

// A decoder that can rest while nobody looks at the picture.
//
// Resting, it takes frames without decoding them, so the stream stays connected and asks for
// nothing, and gives up its memory: the reference pictures of a 1440p stream alone are tens of
// megabytes. What follows refers to frames it never saw, so once it decodes again it refuses
// everything up to the next keyframe, which makes WebRTC ask the sender for one.
class RestingDecoder : public webrtc::VideoDecoder {
 public:
  RestingDecoder(std::unique_ptr<webrtc::VideoDecoder> decoder,
                 std::shared_ptr<const std::atomic<bool>> decoding)
      : decoder_(std::move(decoder)), decoding_(std::move(decoding)) {}

  bool Configure(const Settings& settings) override {
    settings_ = settings;
    rested_ = false;
    return decoder_->Configure(settings);
  }
  int32_t Decode(const webrtc::EncodedImage& image,
                 int64_t render_time_ms) override {
    if (!decoding_->load(std::memory_order_relaxed)) {
      if (!rested_) {
        rested_ = true;
        decoder_->Release();
      }
      return WEBRTC_VIDEO_CODEC_OK;
    }
    if (rested_) {
      if (!image.IsKey())
        return WEBRTC_VIDEO_CODEC_ERROR;
      if (!decoder_->Configure(settings_))
        return WEBRTC_VIDEO_CODEC_ERROR;
      // Some decoders forget it with everything else.
      decoder_->RegisterDecodeCompleteCallback(callback_);
      rested_ = false;
    }
    return decoder_->Decode(image, render_time_ms);
  }
  int32_t RegisterDecodeCompleteCallback(
      webrtc::DecodedImageCallback* callback) override {
    callback_ = callback;
    return decoder_->RegisterDecodeCompleteCallback(callback);
  }
  int32_t Release() override {
    // Released already when it rests.
    return rested_ ? WEBRTC_VIDEO_CODEC_OK : decoder_->Release();
  }
  DecoderInfo GetDecoderInfo() const override {
    return decoder_->GetDecoderInfo();
  }
  const char* ImplementationName() const override {
    return decoder_->ImplementationName();
  }

 private:
  const std::unique_ptr<webrtc::VideoDecoder> decoder_;
  const std::shared_ptr<const std::atomic<bool>> decoding_;
  Settings settings_;
  webrtc::DecodedImageCallback* callback_ = nullptr;
  bool rested_ = false;
};
}  // namespace

VideoDecoderFactory::VideoDecoderFactory()
    : internal_h264_decoder_works_(IsInternalH264DecoderAvailable()) {
#ifdef __APPLE__
  factories_.push_back(livekit_ffi::CreateObjCVideoDecoderFactory());
#endif

#ifdef WEBRTC_ANDROID
  factories_.push_back(CreateAndroidVideoDecoderFactory());
#endif

#if defined(USE_NVIDIA_VIDEO_CODEC)
  if (webrtc::NvidiaVideoDecoderFactory::IsSupported()) {
    factories_.push_back(std::make_unique<webrtc::NvidiaVideoDecoderFactory>());
  }
#endif

  if (!internal_h264_decoder_works_) {
    RTC_LOG(LS_WARNING) << "Internal H264 decoder is unavailable, "
                           "not advertising its formats";
  }
}

std::vector<webrtc::SdpVideoFormat> VideoDecoderFactory::GetSupportedFormats()
    const {
  std::vector<webrtc::SdpVideoFormat> formats;

  for (const auto& factory : factories_) {
    auto supported_formats = factory->GetSupportedFormats();
    formats.insert(formats.end(), supported_formats.begin(),
                   supported_formats.end());
  }

  formats.push_back(webrtc::SdpVideoFormat(webrtc::kVp8CodecName));
  for (const webrtc::SdpVideoFormat& format :
       webrtc::SupportedVP9DecoderCodecs())
    formats.push_back(format);
  if (internal_h264_decoder_works_) {
    for (const webrtc::SdpVideoFormat& h264_format :
         webrtc::SupportedH264DecoderCodecs()) {
      formats.push_back(h264_format);
    }
  }

  formats.push_back(webrtc::SdpVideoFormat(
      webrtc::SdpVideoFormat::AV1Profile0(),
      webrtc::LibaomAv1EncoderSupportedScalabilityModes()));
  return formats;
}

VideoDecoderFactory::CodecSupport VideoDecoderFactory::QueryCodecSupport(
    const webrtc::SdpVideoFormat& format,
    bool reference_scaling) const {
  if (reference_scaling) {
    webrtc::VideoCodecType codec =
        webrtc::PayloadStringToCodecType(format.name);
    if (codec != webrtc::kVideoCodecVP9 && codec != webrtc::kVideoCodecAV1) {
      return {/*is_supported=*/false, /*is_power_efficient=*/false};
    }
  }

  CodecSupport codec_support;
  codec_support.is_supported = format.IsCodecInList(GetSupportedFormats());
  return codec_support;
}

std::unique_ptr<webrtc::VideoDecoder> VideoDecoderFactory::Create(
    const webrtc::Environment& env, const webrtc::SdpVideoFormat& format) {
  auto decoder = CreateDecoder(env, format);
  if (!decoder)
    return nullptr;
  return std::make_unique<RestingDecoder>(std::move(decoder), decoding_);
}

std::unique_ptr<webrtc::VideoDecoder> VideoDecoderFactory::CreateDecoder(
    const webrtc::Environment& env, const webrtc::SdpVideoFormat& format) {
  for (const auto& factory : factories_) {
    for (const auto& supported_format : factory->GetSupportedFormats()) {
      if (supported_format.IsSameCodec(format))
        return factory->Create(env, format);
    }
  }

  // IsSameCodec treats H.264 packetization-modes as distinct codecs, so when
  // the SFU sends mode=0 but the platform factory only advertises mode=1 the
  // strict match above fails. Retry with the factory's packetization-mode so
  // only that parameter is relaxed while the profile-level-id check is kept.
  if (absl::EqualsIgnoreCase(format.name, webrtc::kH264CodecName)) {
    for (const auto& factory : factories_) {
      for (const auto& sf : factory->GetSupportedFormats()) {
        if (!absl::EqualsIgnoreCase(sf.name, webrtc::kH264CodecName))
          continue;
        auto adjusted = format;
        auto it = sf.parameters.find("packetization-mode");
        if (it != sf.parameters.end())
          adjusted.parameters["packetization-mode"] = it->second;
        else
          adjusted.parameters.erase("packetization-mode");
        if (sf.IsSameCodec(adjusted))
          return factory->Create(env, adjusted);
      }
    }
  }

  if (absl::EqualsIgnoreCase(format.name, webrtc::kVp8CodecName))
    return webrtc::CreateVp8Decoder(env);
  if (absl::EqualsIgnoreCase(format.name, webrtc::kVp9CodecName))
    return webrtc::VP9Decoder::Create();
  if (absl::EqualsIgnoreCase(format.name, webrtc::kH264CodecName) &&
      internal_h264_decoder_works_)
    return webrtc::H264Decoder::Create();


#if defined(RTC_DAV1D_IN_INTERNAL_DECODER_FACTORY)
  if (absl::EqualsIgnoreCase(format.name, webrtc::kAv1CodecName)) {
    return std::make_unique<Dav1dWithFewThreads>(
        webrtc::CreateDav1dDecoder(env));
  }
#endif


  RTC_LOG(LS_ERROR) << "No VideoDecoder found for " << format.name;
  return nullptr;
}

}  // namespace livekit_ffi
