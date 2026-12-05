use cpal::traits::{DeviceTrait, HostTrait};
use cpal::{Device, SampleFormat, StreamConfig};
use serde::Serialize;

use crate::config::AudioSourceType;
use crate::error::{AppError, AppResult};

#[derive(Debug, Clone, Serialize)]
pub struct AudioDeviceInfo {
    pub name: String,
    pub source_type: AudioSourceType,
    pub is_default: bool,
    pub default_sample_rate: u32,
    pub default_channels: u16,
    pub host_name: String,
}

pub struct ResolvedCaptureDevice {
    pub device: Device,
    pub device_name: String,
    pub source_type: AudioSourceType,
    pub config: StreamConfig,
    pub sample_format: SampleFormat,
}

/// Enumerates microphones and (on Windows WASAPI) speaker loopback capture devices.
pub fn list_audio_devices() -> AppResult<Vec<AudioDeviceInfo>> {
    let host = cpal::default_host();
    let host_name = format!("{:?}", host.id());
    let mut list = Vec::new();

    // 1. Standard input devices (Microphones)
    let default_in_name = host
        .default_input_device()
        .and_then(|d| d.name().ok());

    if let Ok(inputs) = host.input_devices() {
        for dev in inputs {
            if let Ok(name) = dev.name() {
                if let Ok(cfg) = dev.default_input_config() {
                    list.push(AudioDeviceInfo {
                        is_default: default_in_name.as_deref() == Some(name.as_str()),
                        name,
                        source_type: AudioSourceType::Mic,
                        default_sample_rate: cfg.sample_rate().0,
                        default_channels: cfg.channels(),
                        host_name: host_name.clone(),
                    });
                }
            }
        }
    }

    // 2. WASAPI Loopback output devices (Windows system audio recording without virtual cables)
    #[cfg(target_os = "windows")]
    {
        let default_out_name = host
            .default_output_device()
            .and_then(|d| d.name().ok());

        if let Ok(outputs) = host.output_devices() {
            for dev in outputs {
                if let Ok(name) = dev.name() {
                    if let Ok(cfg) = dev.default_output_config() {
                        list.push(AudioDeviceInfo {
                            is_default: default_out_name.as_deref() == Some(name.as_str()),
                            name,
                            source_type: AudioSourceType::Loopback,
                            default_sample_rate: cfg.sample_rate().0,
                            default_channels: cfg.channels(),
                            host_name: format!("{host_name} (Loopback)"),
                        });
                    }
                }
            }
        }
    }

    Ok(list)
}

/// Resolves the requested CPAL device and native stream config (always respecting WASAPI shared rate).
pub fn resolve_capture_device(
    device_name: Option<&str>,
    source_type: AudioSourceType,
) -> AppResult<ResolvedCaptureDevice> {
    let host = cpal::default_host();

    match source_type {
        AudioSourceType::Mic => {
            let device = if let Some(target) = device_name {
                host.input_devices()
                    .map_err(|e| AppError::Audio(format!("Failed to enumerate inputs: {e}")))?
                    .find(|d| d.name().ok().as_deref() == Some(target))
                    .or_else(|| host.default_input_device())
            } else {
                host.default_input_device()
            }
            .ok_or_else(|| AppError::Audio("No microphone input device available".into()))?;

            let resolved_name = device.name().unwrap_or_else(|_| "Default Microphone".into());
            let supported = device
                .default_input_config()
                .map_err(|e| AppError::Audio(format!("Failed to get input config: {e}")))?;
            let sample_format = supported.sample_format();
            let config: StreamConfig = supported.into();

            Ok(ResolvedCaptureDevice {
                device,
                device_name: resolved_name,
                source_type,
                config,
                sample_format,
            })
        }
        AudioSourceType::Loopback => {
            #[cfg(not(target_os = "windows"))]
            {
                return Err(AppError::Audio(
                    "Native WASAPI Loopback is only supported on Windows".into(),
                ));
            }
            #[cfg(target_os = "windows")]
            {
                let device = if let Some(target) = device_name {
                    host.output_devices()
                        .map_err(|e| AppError::Audio(format!("Failed to enumerate outputs: {e}")))?
                        .find(|d| d.name().ok().as_deref() == Some(target))
                        .or_else(|| host.default_output_device())
                } else {
                    host.default_output_device()
                }
                .ok_or_else(|| {
                    AppError::Audio("No output device available for WASAPI Loopback".into())
                })?;

                let resolved_name = device.name().unwrap_or_else(|_| "Default Output (Loopback)".into());
                // CPAL 0.15 requires querying default_output_config() when opening a loopback input stream
                let supported = device
                    .default_output_config()
                    .map_err(|e| AppError::Audio(format!("Failed to get loopback config: {e}")))?;
                let sample_format = supported.sample_format();
                let config: StreamConfig = supported.into();

                Ok(ResolvedCaptureDevice {
                    device,
                    device_name: resolved_name,
                    source_type,
                    config,
                    sample_format,
                })
            }
        }
    }
}
