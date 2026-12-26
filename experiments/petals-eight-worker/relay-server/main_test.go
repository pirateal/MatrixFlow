package main

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"testing"
	"time"

	libp2p "github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	relayclient "github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/client"
	relayv2 "github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/relay"
	ma "github.com/multiformats/go-multiaddr"
)

func newTestPeerID(t *testing.T) peer.ID {
	t.Helper()
	_, publicKey, err := crypto.GenerateEd25519Key(rand.Reader)
	if err != nil {
		t.Fatalf("generate test peer key: %v", err)
	}
	id, err := peer.IDFromPublicKey(publicKey)
	if err != nil {
		t.Fatalf("derive test peer ID: %v", err)
	}
	return id
}

func TestParsePeerACLRequiresExplicitPolicy(t *testing.T) {
	if _, err := parsePeerACL(""); err == nil {
		t.Fatal("empty peer allow-list must be rejected")
	}

	acl, err := parsePeerACL("*")
	if err != nil {
		t.Fatalf("explicit allow-all policy rejected: %v", err)
	}
	if !acl.allowAll || !acl.contains("any-peer") {
		t.Fatal("explicit '*' policy should allow every peer")
	}
}

func TestPeerACLRestrictsBothCircuitEndpoints(t *testing.T) {
	allowed := newTestPeerID(t)
	denied := newTestPeerID(t)

	acl, err := parsePeerACL(allowed.String())
	if err != nil {
		t.Fatalf("parse peer allow-list: %v", err)
	}
	if !acl.AllowReserve(allowed, nil) {
		t.Fatal("listed peer should be allowed to reserve")
	}
	if acl.AllowReserve(denied, nil) {
		t.Fatal("unlisted peer should not be allowed to reserve")
	}
	if !acl.AllowConnect(allowed, nil, allowed) {
		t.Fatal("listed source and destination should be allowed")
	}
	if acl.AllowConnect(allowed, nil, denied) || acl.AllowConnect(denied, nil, allowed) {
		t.Fatal("a circuit with an unlisted endpoint should be denied")
	}
}

func TestLoadOrCreateIdentityPersistsAcrossStarts(t *testing.T) {
	path := filepath.Join(t.TempDir(), "identity", "relay-key.bin")

	first, err := loadOrCreateIdentity(path)
	if err != nil {
		t.Fatalf("create relay identity: %v", err)
	}
	second, err := loadOrCreateIdentity(path)
	if err != nil {
		t.Fatalf("reload relay identity: %v", err)
	}

	firstBytes, err := crypto.MarshalPrivateKey(first)
	if err != nil {
		t.Fatalf("marshal first identity: %v", err)
	}
	secondBytes, err := crypto.MarshalPrivateKey(second)
	if err != nil {
		t.Fatalf("marshal second identity: %v", err)
	}
	if !bytes.Equal(firstBytes, secondBytes) {
		t.Fatal("relay identity changed between starts")
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("stat identity file: %v", err)
	}
	if info.Mode().Perm()&0077 != 0 {
		t.Fatalf("identity file is accessible to group/other: mode %o", info.Mode().Perm())
	}
}

func TestPublicAddressFactoryAddsTCPAndQUIC(t *testing.T) {
	factory, err := publicAddressFactory("8.8.8.8", 4001, 4002)
	if err != nil {
		t.Fatalf("create public address factory: %v", err)
	}

	wildcard, err := ma.NewMultiaddr("/ip4/0.0.0.0/tcp/1234")
	if err != nil {
		t.Fatal(err)
	}
	private, err := ma.NewMultiaddr("/ip4/127.0.0.1/tcp/1234")
	if err != nil {
		t.Fatal(err)
	}

	got := factory([]ma.Multiaddr{wildcard, private})
	seen := make(map[string]bool, len(got))
	for _, addr := range got {
		seen[addr.String()] = true
	}
	if seen[wildcard.String()] {
		t.Fatal("wildcard listen address must not be advertised")
	}
	if !seen[private.String()] {
		t.Fatal("existing non-wildcard address should be preserved")
	}
	if !seen["/ip4/8.8.8.8/tcp/4001"] {
		t.Fatal("public TCP address was not added")
	}
	if !seen["/ip4/8.8.8.8/udp/4002/quic-v1"] {
		t.Fatal("public QUIC address was not added")
	}
}

func TestPublicAddressFactoryRejectsPrivateIP(t *testing.T) {
	if _, err := publicAddressFactory("192.168.1.10", 4001, 4001); err == nil {
		t.Fatal("private public-ip value must be rejected")
	}
}


func TestBuildRelayResourcesSetsHighCapacityLimit(t *testing.T) {
	resources, err := buildRelayResources(256, 45*time.Minute, 16, 32*1024)
	if err != nil {
		t.Fatalf("build relay resources: %v", err)
	}
	if resources.Limit == nil {
		t.Fatal("relay limit is nil")
	}
	if resources.Limit.Data != 256*1024*1024 {
		t.Fatalf("expected 256 MiB per-direction limit, got %d bytes", resources.Limit.Data)
	}
	if resources.Limit.Duration != 45*time.Minute {
		t.Fatalf("unexpected circuit duration: %s", resources.Limit.Duration)
	}
	if resources.MaxCircuits != 16 || resources.BufferSize != 32*1024 {
		t.Fatalf("unexpected relay resource tuning: max circuits=%d buffer=%d", resources.MaxCircuits, resources.BufferSize)
	}
}

func TestHighCapacityRelayCarriesMoreThan128KiBOnOneCircuit(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()

	source, err := libp2p.New(libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"))
	if err != nil {
		t.Fatalf("create source peer: %v", err)
	}
	defer source.Close()

	destination, err := libp2p.New(libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"))
	if err != nil {
		t.Fatalf("create destination peer: %v", err)
	}
	defer destination.Close()

	resources, err := buildRelayResources(256, 45*time.Minute, 16, 32*1024)
	if err != nil {
		t.Fatalf("build relay resources: %v", err)
	}
	acl := &peerACL{allowed: map[peer.ID]struct{}{
		source.ID():      {},
		destination.ID(): {},
	}}

	relayHost, err := libp2p.New(
		libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"),
		libp2p.ForceReachabilityPublic(),
		libp2p.EnableRelayService(relayv2.WithResources(resources), relayv2.WithACL(acl)),
	)
	if err != nil {
		t.Fatalf("create relay host: %v", err)
	}
	defer relayHost.Close()

	const testProtocol = "/matrixflow/relay-capacity-test/1.0.0"
	handlerResult := make(chan error, 1)
	source.SetStreamHandler(testProtocol, func(stream network.Stream) {
		defer stream.Close()
		payload, readErr := io.ReadAll(stream)
		if readErr == nil {
			_, readErr = stream.Write(payload)
		}
		if readErr == nil {
			readErr = stream.CloseWrite()
		}
		handlerResult <- readErr
	})

	relayInfo := peer.AddrInfo{ID: relayHost.ID(), Addrs: relayHost.Addrs()}
	if err := destination.Connect(ctx, relayInfo); err != nil {
		t.Fatalf("connect destination to relay: %v", err)
	}
	reservation, err := relayclient.Reserve(ctx, source, relayInfo)
	if err != nil {
		t.Fatalf("reserve source on relay: %v", err)
	}

	const payloadSize = (256 << 10) + (1 << 20) + (4 << 20)
	if reservation.LimitData < payloadSize {
		t.Fatalf("relay advertised only %d bytes, need at least %d", reservation.LimitData, payloadSize)
	}

	circuitAddr, err := ma.NewMultiaddr(fmt.Sprintf("/p2p/%s/p2p-circuit/p2p/%s", relayHost.ID(), source.ID()))
	if err != nil {
		t.Fatalf("build relay circuit address: %v", err)
	}
	if err := destination.Connect(ctx, peer.AddrInfo{ID: source.ID(), Addrs: []ma.Multiaddr{circuitAddr}}); err != nil {
		t.Fatalf("connect destination through relay: %v", err)
	}

	conns := destination.Network().ConnsToPeer(source.ID())
	if len(conns) == 0 || !conns[0].Stat().Transient {
		t.Fatal("expected a relayed transient connection to the source peer")
	}

	stream, err := destination.NewStream(network.WithUseTransient(ctx, "relay-capacity-test"), source.ID(), testProtocol)
	if err != nil {
		t.Fatalf("open relayed test stream: %v", err)
	}
	defer stream.Close()
	if err := stream.SetDeadline(time.Now().Add(30 * time.Second)); err != nil {
		t.Fatalf("set stream deadline: %v", err)
	}

	payload := make([]byte, payloadSize)
	if _, err := rand.Read(payload); err != nil {
		t.Fatalf("generate payload: %v", err)
	}
	expectedDigest := sha256.Sum256(payload)
	written := 0
	for written < len(payload) {
		n, writeErr := stream.Write(payload[written:])
		if writeErr != nil {
			t.Fatalf("write payload at %d/%d bytes: %v", written, len(payload), writeErr)
		}
		if n == 0 {
			t.Fatalf("write made no progress at %d/%d bytes", written, len(payload))
		}
		written += n
	}
	if err := stream.CloseWrite(); err != nil {
		t.Fatalf("close request write side: %v", err)
	}

	echoed, err := io.ReadAll(stream)
	if err != nil {
		t.Fatalf("read relayed echo: %v", err)
	}
	if len(echoed) != len(payload) {
		t.Fatalf("echo length mismatch: got %d, want %d", len(echoed), len(payload))
	}
	if got := sha256.Sum256(echoed); got != expectedDigest {
		t.Fatalf("echo SHA-256 mismatch: got %x, want %x", got, expectedDigest)
	}
	select {
	case handlerErr := <-handlerResult:
		if handlerErr != nil {
			t.Fatalf("relay echo handler: %v", handlerErr)
		}
	case <-ctx.Done():
		t.Fatalf("relay echo handler did not finish: %v", ctx.Err())
	}
}
