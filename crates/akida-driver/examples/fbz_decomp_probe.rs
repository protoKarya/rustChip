fn read_varint(data: &[u8]) -> Option<(usize, usize)> {
    let mut result: u64 = 0;
    let mut shift = 0;
    for (i, &byte) in data.iter().take(10).enumerate() {
        result |= u64::from(byte & 0x7f) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            return Some((result as usize, i + 1));
        }
    }
    None
}

fn main() {
    for path in [
        "/opt/Gaia/data/akida/ds-cnn-kws-v1.fbz",
        "/opt/Gaia/data/akida/gxnor-mnist-v1.fbz",
        "/opt/Gaia/data/akida/mobilenet-imagenet-a025-v1.fbz",
        "/opt/Gaia/data/akida/akidanet-plantvillage-v1.fbz",
    ] {
        let data = std::fs::read(path).unwrap();
        let (n, vb) = read_varint(&data).unwrap();
        let last = data.iter().rposition(|&b| b != 0).unwrap();
        let trimmed = &data[..=last];
        let whole = snap::raw::Decoder::new().decompress_vec(&data);
        let trim = snap::raw::Decoder::new().decompress_vec(trimmed);
        let mut extra_hit = None;
        for extra in 1..=8 {
            let end = (last + extra).min(data.len() - 1);
            if let Ok(d) = snap::raw::Decoder::new().decompress_vec(&data[..=end]) {
                extra_hit = Some((extra, d.len()));
                if d.len() == n {
                    break;
                }
            }
        }
        println!(
            "{path} declared={n} vb={vb} last={last} whole={:?} trim={:?} extra={extra_hit:?}",
            whole.as_ref().map(|d| d.len()).ok(),
            trim.as_ref().map(|d| d.len()).ok(),
        );
    }
}
