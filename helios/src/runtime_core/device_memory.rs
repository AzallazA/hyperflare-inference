/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Observe memory before creating CUDA contexts, so occupied limits include driver setup.

use std::ffi::{CStr, c_char, c_int};

use super::{NativeResources, driver::Driver, format::invalid, memory::MemorySnapshot};
use crate::Result;
use crate::nvml::Nvml;

fn nvml_error(operation: &str, status: c_int) -> crate::Error {
    invalid(format!(
        "occupied memory accounting: {operation} failed with NVML error {status}"
    ))
}

/// CUDA's cuMemGetInfo requires a context. NVML can observe discrete memory without one.
/// Its device is resolved by PCI address so CUDA visibility and NVML ordinals cannot disagree.
unsafe fn discrete_free(pci: &[c_char]) -> Result<u64> {
    let nvml = Nvml::load()
        .map_err(|e| invalid(format!("occupied memory limits require NVIDIA NVML: {e}")))?;
    // SAFETY: `pci` is NUL-terminated by `cuDeviceGetPCIBusId`.
    let bus_id = unsafe { CStr::from_ptr(pci.as_ptr()) };
    let handle = nvml
        .device_by_pci_bus_id(bus_id)
        .map_err(|code| nvml_error("nvmlDeviceGetHandleByPciBusId_v2", code))?;
    let memory = nvml
        .device_memory_info(handle)
        .map_err(|code| nvml_error("nvmlDeviceGetMemoryInfo", code))?;
    Ok(memory.free)
}

impl NativeResources {
    pub(super) unsafe fn memory_before_context(ordinal: i32) -> Result<MemorySnapshot> {
        let driver = Driver::load()?;
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let (mut device, mut integrated, mut total) = (0, 0, 0usize);
            driver.check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
            driver.check(
                "cuDeviceGetAttribute(INTEGRATED)",
                (driver.device_attribute)(&mut integrated, 18, device),
            )?;
            driver.check(
                "cuDeviceTotalMem_v2",
                (driver.device_total_memory)(&mut total, device),
            )?;
            let free = if integrated == 0 {
                let mut pci = [0; 32];
                driver.check(
                    "cuDeviceGetPCIBusId",
                    (driver.device_pci_bus_id)(pci.as_mut_ptr(), pci.len() as c_int, device),
                )?;
                discrete_free(&pci)?.min(total as u64)
            } else {
                #[cfg(unix)]
                {
                    let info =
                        std::fs::read_to_string("/proc/meminfo").map_err(|e| e.to_string())?;
                    super::memory::shared_available(&info, usize::MAX)? as u64
                }
                #[cfg(windows)]
                {
                    use windows_sys::Win32::System::SystemInformation::{
                        GlobalMemoryStatusEx, MEMORYSTATUSEX,
                    };
                    let mut status: MEMORYSTATUSEX = std::mem::zeroed();
                    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
                    if GlobalMemoryStatusEx(&mut status) == 0 {
                        return Err(std::io::Error::last_os_error().to_string().into());
                    }
                    // Windows keeps the GPU carveout outside CPU-visible physical RAM.
                    let mut pci = [0; 32];
                    driver.check(
                        "cuDeviceGetPCIBusId",
                        (driver.device_pci_bus_id)(pci.as_mut_ptr(), pci.len() as c_int, device),
                    )?;
                    // Both remain bounded by the commit this process can obtain.
                    status
                        .ullAvailPhys
                        .saturating_add(discrete_free(&pci)?)
                        .min(total as u64)
                        .min(super::memory::commit_available()?)
                }
            };
            Ok(MemorySnapshot {
                free,
                total: total as u64,
            })
        }
    }
}
