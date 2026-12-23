//! Server-sent event framing: bytes in, the `data` of each event out.

/// Length of the part of `bytes` that ends with the last blank line, which closes an event.
pub(super) fn whole_events(bytes: &[u8]) -> usize {
    let (mut end, mut line_start) = (0, 0);
    for (i, _) in bytes.iter().enumerate().filter(|(_, b)| **b == b'\n') {
        if matches!(&bytes[line_start..i], b"" | b"\r") {
            end = i + 1;
        }
        line_start = i + 1;
    }
    end
}

#[derive(Default)]
pub(super) struct Decoder {
    /// Bytes of a line whose end has not arrived.
    partial: Vec<u8>,
    data: Vec<u8>,
    has_data: bool,
}

impl Decoder {
    pub fn push(&mut self, bytes: &[u8]) -> Vec<Vec<u8>> {
        let mut events = Vec::new();
        let mut rest = bytes;
        while let Some(end) = rest.iter().position(|b| *b == b'\n') {
            let mut line = std::mem::take(&mut self.partial);
            line.extend_from_slice(&rest[..end]);
            rest = &rest[end + 1..];
            self.line(&line, &mut events);
        }
        self.partial.extend_from_slice(rest);
        events
    }

    /// The last event, when the stream ended without the blank line that closes it.
    pub fn finish(&mut self) -> Option<Vec<u8>> {
        let mut events = Vec::new();
        let line = std::mem::take(&mut self.partial);
        self.line(&line, &mut events);
        self.line(b"", &mut events);
        events.pop()
    }

    fn line(&mut self, line: &[u8], events: &mut Vec<Vec<u8>>) {
        let line = line.strip_suffix(b"\r").unwrap_or(line);
        let line = line.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(line);
        if line.is_empty() {
            if std::mem::take(&mut self.has_data) {
                events.push(std::mem::take(&mut self.data));
            }
        } else if let Some(value) = line.strip_prefix(b"data:") {
            if self.has_data {
                self.data.push(b'\n');
            }
            self.has_data = true;
            self.data
                .extend_from_slice(value.strip_prefix(b" ").unwrap_or(value));
        }
        // `event:`, `id:`, `retry:` and comments carry nothing the JSON does not.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_survive_any_split_and_line_ending() {
        let wire = b"event: a\r\ndata: {\"x\":\r\ndata: 1}\r\n\r\n: ping\n\ndata:two\n\ndata: tail";
        for size in 1..wire.len() {
            let mut d = Decoder::default();
            let mut got: Vec<Vec<u8>> = wire.chunks(size).flat_map(|c| d.push(c)).collect();
            got.extend(d.finish());
            assert_eq!(
                got,
                vec![b"{\"x\":\n1}".to_vec(), b"two".to_vec(), b"tail".to_vec()]
            );
        }
    }
}
